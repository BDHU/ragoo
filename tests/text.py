import sys
worksapce_dir = '/home/me/workspace/fluid'
sys.path.append(worksapce_dir)

import fluid
from fluid import Op, Value, Text


test_text = Text('Hello, World!')
print(test_text)