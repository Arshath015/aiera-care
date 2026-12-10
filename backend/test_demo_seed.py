import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = """
import json
from main import Patient, Prescription, SessionLocal, Visit, seed_demo_patient
seed_demo_patient()
seed_demo_patient()
s = SessionLocal()
p = s.query(Patient).all()
print(json.dumps({"patients": [(x.id, x.name, x.phone) for x in p], "visits": s.query(Visit).count(),
                  "rx": sorted(r.medication for r in s.query(Prescription).all())}))
"""


def run(**extra):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        env = {**os.environ, "DATABASE_URL": "sqlite:///" + os.path.join(folder, "seed.db").replace("\\", "/"), **extra}
        env["AIERA_DEMO_CALLER_NUMBER"] = "+91 90000 00011"   # backend/.env must not leak a real number into tests
        out = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, cwd=os.path.dirname(__file__))
        assert out.returncode == 0, out.stderr[-2000:]
        return json.loads(out.stdout.strip().splitlines()[-1])


class DemoSeedTests(unittest.TestCase):
    def test_off_by_default(self):
        result = run(AIERA_SEED_DEMO_PATIENT="0")
        self.assertEqual(result["patients"], [])

    def test_loads_one_approved_consultation_once(self):
        result = run(AIERA_SEED_DEMO_PATIENT="1", AIERA_DEMO_PATIENT_NAME="Sample Person")
        self.assertEqual(len(result["patients"]), 1)
        patient_id, name, phone = result["patients"][0]
        self.assertEqual((patient_id, name), ("1001", "Sample Person"))
        self.assertEqual(phone, "+91 90000 00011")   # the public mock number unless an env var overrides it
        self.assertEqual(result["visits"], 1)
        self.assertEqual(result["rx"], ["Calamine lotion", "Cetirizine"])


if __name__ == "__main__":
    unittest.main()
