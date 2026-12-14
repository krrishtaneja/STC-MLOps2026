
from locust import HttpUser, between, task


class MachineFailureUser(HttpUser):

    wait_time = between(0.1, 0.5)

    @task
    def predict_failure(self):

        payload = {
            "type": "L",
            "air_temperature": 300.0,
            "process_temperature": 310.0,
            "rotational_speed": 1500,
            "torque": 45.0,
            "tool_wear": 120
        }

        with self.client.post(
            "/predict",
            json=payload,
            catch_response=True,
            timeout=10
        ) as response:

            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}"
                )
            else:
                try:
                    result = response.json()

                    if "failure_probability" not in result:
                        response.failure(
                            "Missing failure probability"
                        )
                    else:
                        response.success()

                except ValueError:
                    response.failure("Invalid JSON")
