#!/usr/bin/env python3
import sys
sys.path.insert(0, 'D:\\PLOFA\\plofa')

from defensive_ownership import (
    select_owner, owner_claim_score, role_claim, 
    contain_propensity, ownership_enabled,
    CONTAIN_SITES, CLAIM_DISTANCE_M, ACTION_NAMES
)
print('defensive_ownership imports OK')

from defensive_authority import (
    authority_enabled, own_read, read_usable, read_meta,
    claim_score as auth_claim_score, commit_propensity, dna_suitability,
    select_claimant, select_owner_authority,
    press_decision, filter_race_defenders,
    filter_shot_blockers, select_pass_blocker_authority,
    select_aerial_defenders_authority, select_aerial_defender_authority,
    select_fouler_authority, transition_press_decision,
    chase_decision, keeper_ball_read,
    MIN_CERTAINTY, MIN_READINESS, _flag_on, reset_probe, probe_snapshot
)
print('defensive_authority imports OK')

print(f'CLAIM_DISTANCE_M = {CLAIM_DISTANCE_M}')
print(f'CONTAIN_SITES = {CONTAIN_SITES}')
print(f'authority_enabled() = {authority_enabled()}')
print(f'role_claim("CB") = {role_claim("CB")}')
print(f'role_claim("ST") = {role_claim("ST")}')
# Since role_claim now returns 1.0 for all positions (no role weights)
assert role_claim("CB") == 1.0, "role_claim should return 1.0"
assert role_claim("ST") == 1.0, "role_claim should return 1.0"
print('role_claim assertions passed - no role-based weights')

# Check ROLE_CLAIM_WEIGHTS is gone
import defensive_ownership as do
assert not hasattr(do, 'ROLE_CLAIM_WEIGHTS'), "ROLE_CLAIM_WEIGHTS should be removed"
print('ROLE_CLAIM_WEIGHTS successfully removed')

print()
print('All verification checks passed!')
