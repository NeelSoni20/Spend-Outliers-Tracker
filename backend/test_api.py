"""Comprehensive test suite for Spend Outlier Tracker FastAPI backend."""

from __future__ import annotations

import os
import tempfile

from fastapi.testclient import TestClient


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        os.environ["SQLITE_DB_PATH"] = os.path.join(tmpdir, "test_spend_outlier.db")
        os.environ["APP_SECRET"] = "test-secret-for-ci"

        from app import app
        import db

        # 0. Verify Postgres URL parsing, SSL mode, and SQL placeholder translation
        assert db._q("SELECT * FROM users WHERE id = ?", "%s") == "SELECT * FROM users WHERE id = %s"
        ctx_render = db._ssl_context_for("dpg-abc123.oregon-postgres.render.com", "")
        assert ctx_render is not None and ctx_render.check_hostname is False
        ctx_strict = db._ssl_context_for("ep-123.neon.tech", "verify-full")
        assert ctx_strict is not None and ctx_strict.check_hostname is True

        with TestClient(app) as client:
            # 1. Public health check
            health = client.get("/health")
            assert health.status_code == 200, health.text
            h = health.json()
            print("HEALTH:", h)
            assert h["status"] == "ok"
            assert h["db_backend"] == "sqlite"

        # 2. Protected routes require authentication
            unauth = client.get("/dashboard")
            assert unauth.status_code == 401

            # 3. Sign up personal user (starts completely empty)
            signup = client.post(
                "/auth/signup",
                json={
                    "name": "Aarav Test",
                    "email": "aarav@example.in",
                    "password": "password123",
                    "monthly_budget": 10000,
                },
            )
            assert signup.status_code == 200, signup.text
            auth_data = signup.json()
            token = auth_data["token"]
            headers = {"Authorization": f"Bearer {token}"}
            assert auth_data["user"]["email"] == "aarav@example.in"
            assert auth_data["user"]["monthly_budget"] == 10000.0

            # Duplicate email rejected
            dup = client.post(
                "/auth/signup",
                json={
                    "name": "Dup",
                    "email": "aarav@example.in",
                    "password": "password123",
                    "monthly_budget": 10000,
                },
            )
            assert dup.status_code == 409

            # Wrong password rejected; valid login succeeds; /auth/me succeeds
            bad_login = client.post(
                "/auth/login",
                json={"email": "aarav@example.in", "password": "wrongpassword"},
            )
            assert bad_login.status_code == 401
            good_login = client.post(
                "/auth/login",
                json={"email": "aarav@example.in", "password": "password123"},
            )
            assert good_login.status_code == 200
            assert good_login.json()["user"]["name"] == "Aarav Test"
            me_res = client.get("/auth/me", headers=headers)
            assert me_res.status_code == 200 and me_res.json()["user"]["email"] == "aarav@example.in"

            # Empty personal dashboard starts at 0
            dash_empty = client.get("/dashboard?sensitivity=standard", headers=headers)
            assert dash_empty.status_code == 200
            assert dash_empty.json()["total_spend"] == 0.0
            assert dash_empty.json()["outliers"] == []

            # 4. Personal small-category spike detection on 5th transaction
            for amt in (35, 45, 40, 50):
                res = client.post(
                    "/transactions",
                    headers=headers,
                    json={"amount": amt, "merchant": "Namma Metro", "category": "Auto"},
                )
                assert res.status_code == 200, res.text
                assert res.json()["outlier_alert"] is False

            small_spike = client.post(
                "/transactions",
                headers=headers,
                json={"amount": 320, "merchant": "Rapido Airport", "category": "Auto"},
            )
            assert small_spike.status_code == 200, small_spike.text
            sp = small_spike.json()
            print("5TH TX SMALL-CAT OUTLIER:", sp["outlier_alert"], sp["transaction"]["category"], sp["message"])
            assert sp["outlier_alert"] is True
            assert sp["transaction"]["category"] == "Travel"

            # 5. Budget pace warning check (even non-outlier spend exceeding monthly budget pace)
            budget_upd = client.patch("/auth/budget", headers=headers, json={"monthly_budget": 500})
            assert budget_upd.status_code == 200
            assert budget_upd.json()["user"]["monthly_budget"] == 500.0

            pace_tx = client.post(
                "/transactions",
                headers=headers,
                json={"amount": 250, "merchant": "Swiggy Lunch", "category": "Auto"},
            )
            assert pace_tx.status_code == 200, pace_tx.text
            pt = pace_tx.json()
            print("BUDGET PACE ALERT:", pt["budget_alert"], pt["budget_message"])
            assert pt["budget_alert"] is True

            # 6. User isolation check: second user cannot view or delete user 1 transactions
            user2 = client.post(
                "/auth/signup",
                json={
                    "name": "Priya",
                    "email": "priya@example.in",
                    "password": "password123",
                    "monthly_budget": 15000,
                },
            ).json()
            headers2 = {"Authorization": f"Bearer {user2['token']}"}
            assert client.get("/transactions", headers=headers2).json() == []
            forbid_del = client.delete(f"/transactions/{sp['transaction']['id']}", headers=headers2)
            assert forbid_del.status_code == 404

            # 7. Seed sample + strict mode + CSV + validation + delete + clear
            seeded = client.post("/transactions/seed-sample", headers=headers2)
            assert seeded.status_code == 200
            assert seeded.json()["seeded"] >= 80

            dash_std = client.get("/dashboard?sensitivity=standard", headers=headers2).json()
            dash_strict = client.get("/dashboard?sensitivity=strict", headers=headers2).json()
            print("SEEDED DASHBOARD:", len(dash_std["categories"]), "std outliers:", len(dash_std["outliers"]), "strict outliers:", len(dash_strict["outliers"]))
            assert len(dash_std["categories"]) >= 4
            assert len(dash_std["outliers"]) >= 1

            txs = client.get("/transactions?limit=30", headers=headers2)
            assert txs.status_code == 200 and len(txs.json()) == 30
            first_id = txs.json()[0]["id"]
            assert client.delete(f"/transactions/{first_id}", headers=headers2).status_code == 200
            assert client.delete(f"/transactions/{first_id}", headers=headers2).status_code == 404

            # Validation checks
            assert client.post("/transactions", headers=headers2, json={"amount": -10, "merchant": "Zomato"}).status_code == 422
            assert client.post("/transactions", headers=headers2, json={"amount": 100, "merchant": "   "}).status_code == 422
            assert client.post("/transactions", headers=headers2, json={"amount": 100, "merchant": "Zomato", "date": "2026-99-99"}).status_code == 422

            csv_res = client.get("/export/csv", headers=headers2)
            assert csv_res.status_code == 200
            assert "merchant,category" in csv_res.text

            cleared = client.delete("/transactions", headers=headers2)
            assert cleared.status_code == 200
            assert client.get("/transactions", headers=headers2).json() == []
            print("ALL BACKEND TESTS PASSED")


if __name__ == "__main__":
    main()
