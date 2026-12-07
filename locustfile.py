import random
import uuid
from locust import HttpUser, task, between

WARM_QUERIES = [
    {"question": "What is Anarchism?", "tenant_id": "acme_corp", "user_groups": ["public"]},
    {"question": "Explain libertarian socialism.", "tenant_id": "acme_corp", "user_groups": ["public"]},
    {"question": "What is Anarchism?", "tenant_id": "globex_inc", "user_groups": ["finance"]},
]

class MultiTenantRagUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task(4)
    def ask_cached_faq(self):
        payload = random.choice(WARM_QUERIES)
        with self.client.post("/ask", json=payload, name="/ask [warm-cache]", catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif "answer" not in resp.json():
                resp.failure("Missing answer field")

    @task(1)
    def ask_uncached_query(self):
        payload = {
            "question": f"Summarize key historical movements in political philosophy ({uuid.uuid4().hex[:6]})",
            "tenant_id": "acme_corp",
            "user_groups": ["public"],
        }
        with self.client.post("/ask", json=payload, name="/ask [cold-path]", catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")