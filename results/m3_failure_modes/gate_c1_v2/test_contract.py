import copy
import hashlib
from pathlib import Path
import runpy
import tempfile
import unittest

contract = runpy.run_path(str(Path(__file__).with_name("contract.py")))


class ReceiptTest(unittest.TestCase):
    def test_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"stage"
            contract["new_output"](folder)
            with self.assertRaises(FileExistsError):
                contract["new_output"](folder)
            outputs = {}
            for name in ("summary.json", "pairs.jsonl"):
                (folder/name).write_bytes(name.encode())
                outputs[name] = hashlib.sha256(name.encode()).hexdigest()
            endpoints = {f"{a}-s{i}":hashlib.sha256(f"{a}{i}".encode()).hexdigest()
                         for a in ("ppo","sac") for i in range(3)}
            prior = 49.05969587498112
            receipt = dict(status="passed", version="c1-v2", stage="diagnostic",
                           registration_sha256="seal", seconds=10, prior_seconds=prior,
                           counts=dict(completed=1024,resets=1024,steps=42000), outputs=outputs,
                           initial_state_sha256=endpoints, final_state_sha256=endpoints)
            def check(r):
                contract["validate"](r, folder,"c1-v2","diagnostic","seal",endpoints,
                                     1024,outputs,prior,1800)
            check(receipt)
            for key,value in dict(status="stopped",version="v1",stage="assessment",registration_sha256="old",
                                  counts=dict(completed=1,resets=1024,steps=42000),outputs={},
                                  initial_state_sha256={},final_state_sha256={},
                                  prior_seconds=0,seconds=1751).items():
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check(dict(receipt, **{key:value}))
            (folder/"pairs.jsonl").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check(receipt)


if __name__ == "__main__":
    unittest.main()
