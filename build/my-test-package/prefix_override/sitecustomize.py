import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/takenoyama/rl_ws/RL_2026AIchallene/install/my-test-package'
