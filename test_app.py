import unittest
from app import app

class TestHelpdeskChatbot(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_hr_leave_intent(self):
        res = self.client.post("/chat", json={"message": "check my leave balance"})
        data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(data["intent"], "leave_balance")

    def test_it_ticket_intent(self):
        res = self.client.post("/chat", json={"message": "laptop and vpn issue"})
        data = res.get_json()
        self.assertEqual(res.status_code, 200)
        self.assertEqual(data["intent"], "it_ticket")

    def test_fallback_on_unknown_query(self):
        res = self.client.post("/chat", json={"message": "order pizza for lunch"})
        data = res.get_json()
        self.assertEqual(data["intent"], "fallback")

    def test_empty_message_returns_400(self):
        res = self.client.post("/chat", json={"message": ""})
        self.assertEqual(res.status_code, 400)

if __name__ == "__main__":
    unittest.main()
