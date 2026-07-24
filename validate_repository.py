import os
import sys
import importlib.util

errors = []

# 1. Syntax check for .py files
for root, dirs, files in os.walk('.'):
    for f in files:
        if f.endswith('.py'):
            path = os.path.join(root, f)
            try:
                import py_compile
                py_compile.compile(path, doraise=True)
            except Exception as e:
                errors.append((path, str(e)))

# 2. Basic import checks
try:
    spec = importlib.util.spec_from_file_location('feature_pipeline', 'feature_pipeline.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
except Exception as e:
    errors.append(('feature_pipeline import', str(e)))

try:
    spec = importlib.util.spec_from_file_location('app', 'app.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
except Exception as e:
    errors.append(('app import', str(e)))

if errors:
    print('Validation errors:')
    for p, msg in errors:
        print(p, msg)
    sys.exit(2)
print('Repository validation passed (basic checks).')
