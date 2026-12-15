"""Quick check-in from the terminal: "from now on I am doing X".

    python scripts/checkin.py "Deep Work"          # appends a row to data/my_log.csv
    python scripts/checkin.py "quick check" --log other.csv
    python scripts/checkin.py --list               # show the activity names
    python scripts/checkin.py --show               # print the last 10 check-ins

Or `make checkin STATE="Deep Work"`. The log stays on this computer; the app reads it under "My check-in log".
"""

import argparse
from pathlib import Path

from driftoff import io as dio
from driftoff.config import STATES

DEFAULT_LOG = Path(__file__).resolve().parent.parent / "data" / "my_log.csv"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Log what you are doing right now.")
    parser.add_argument("state", nargs="?", help="activity name (case does not matter)")
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG, help=f"log file (default {DEFAULT_LOG})")
    parser.add_argument("--list", action="store_true", help="list the activity names and exit")
    parser.add_argument("--show", action="store_true", help="show the last 10 check-ins and exit")
    args = parser.parse_args(argv)

    if args.list:
        print("\n".join(STATES))
        return 0
    if args.show:
        if not args.log.exists():
            print(f"no check-ins yet ({args.log})")
            return 0
        df, _ = dio.read_log(args.log)
        print(df.tail(10).to_string(index=False))
        return 0
    if not args.state:
        parser.error(f"give an activity, one of: {', '.join(STATES)}")
    try:
        name = dio.append_checkin(args.log, args.state)
    except ValueError as err:
        parser.error(str(err))
    print(f"logged: {name}  ->  {args.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
