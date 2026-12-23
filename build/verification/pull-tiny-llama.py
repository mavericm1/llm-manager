#!/usr/bin/env python3
"""Install and verify the dual-format Tiny Random Llama engine fixtures."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

# Pin both Hub revisions and llmmgr set digests, including tokenizer files.
FIXTURES = {
    "hf:aladar/tiny-random-LlamaForCausalLM-GGUF@6a57244a5aa2fcff3bd09899c8266a6a2df714a9":
        "7613c13fd65579f362bdb61d7d19db76534d6cb0f7437c196a017fc01a1a905d",
    "hf:hf-internal-testing/tiny-random-LlamaForCausalLM@9fb191250dd56d0ba7ec9785a025ed29c03d5998":
        "81fd2224984041fd96d04afee75086cee60c0239a5a2541091ef16600c156c58",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llmmgr", default="llmmgr", help="path to the llmmgr executable")
    args = parser.parse_args()
    for ref, digest in FIXTURES.items():
        subprocess.run([args.llmmgr, "pull", ref], check=True)
        report = json.loads(subprocess.check_output([args.llmmgr, "inspect", "--json", ref]))
        if report["set"]["set_digest"] != digest:
            raise SystemExit(f"Unexpected model set for {ref}")
        for member in report["members"]:
            path = Path(member["abs_path"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != member["sha256"]:
                raise SystemExit(f"Checksum mismatch for {path}")
        target = report["base_dir"]
        if report["set"]["format"] == "gguf":
            target = report["members"][0]["abs_path"]
        print(f"{report['set']['format']}: {target}")


if __name__ == "__main__":
    main()
