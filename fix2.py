#!/usr/bin/env python3
with open('D:\\PLOFA\\plofa\\defensive_ownership.py', 'r') as f:
    content = f.read()

# Replace the role_claim function (lines 239-240 area)
# Old: def role_claim(position: str) -> float:\n    return float(ROLE_CLAIM_WEIGHTS.get(str(position or "").upper(), 0.35))
# New: def role_claim(position: str) -> float:\n    \"\"\"Role claim: all positions equal, differentiation from read/readiness.\"\"\"\n    return 1.0

old_role_claim = """def role_claim(position: str) -> float:
    return float(ROLE_CLAIM_WEIGHTS.get(str(position or "").upper(), 0.35))"""

new_role_claim = """def role_claim(position: str) -> float:
    \"\"\"Role claim: all positions equal, differentiation from read/readiness.\"\"\"\n    return 1.0"""

if old_role_claim in content:
    content = content.replace(old_role_claim, new_role_claim)
    # Also update owner_claim_score to not reference role_claim in a way that fails
    old_ocs = '''    role = role_claim(_position(player))'''
    new_ocs = '''    role = 1.0'''
    if old_ocs in content:
        content = content.replace(old_ocs, new_ocs)
    with open('D:\\PLOFA\\plofa\\defensive_ownership.py', 'w') as f:
        f.write(content)
    print('Fixed role_claim and owner_claim_score')
else:
    print('Old role_claim not found')
    # Show surrounding content
    lines = content.split('\n')
    for i in range(238, 250):
        print(f'{i}: {repr(lines[i])}')
