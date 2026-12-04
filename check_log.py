import sys, os, time
log_file = sys.argv[1] if len(sys.argv) > 1 else 'c:/holo/inverse_v2_origfwd_log.txt'
if not os.path.exists(log_file):
    print(f"File not found: {log_file}")
    sys.exit(1)
lines = open(log_file).readlines()
print(f"Total lines: {len(lines)}")
for l in lines[-15:]:
    print(l.rstrip())
