"""
Usage:  python main.py <command> [arguments of the command]
"""
import importlib
import sys

# command -> module with a function main(argv)
COMMANDS = {
    "infgen": "cab.infgen.cli",     # inference generator: measures accuracy and energy per question and budget (GPU)
    "polgen": "cab.polgen.cli",     # policy generator: measurement data + CI of the policy year -> policies
    "eval": "cab.peval.cli",        # evaluation: policies on the test questions and the CI of the evaluation year
    "variants": "cab.pvar.cli",     # variants: fixed budget, difficulty-only, carbon-only
    "plots": "cab.plots.cli",       # figures and tables of the thesis: python main.py plots <name>
    "firstbox": "cab.infgen.first_box",   # judgment "only the first box counts" -> first_box.jsonl
    "infserv": "cab.infserv.cli",   # online service: policy + current CI -> budget -> answer of the model
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit("Calling: python main.py <" + "|".join(COMMANDS) + "> [arguments]")

    module = importlib.import_module(COMMANDS[sys.argv[1]])
    module.main(sys.argv[2:])


if __name__ == "__main__":      
    main()
