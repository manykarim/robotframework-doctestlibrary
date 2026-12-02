# Spec Delta

## ADDED Requirements

### Requirement: orb and sift are deprecated for movement detection
`movement_detection=orb` and `movement_detection=sift` SHALL still be accepted, SHALL log a deprecation warning once per library instance, and SHALL use the image-based movement check that `template` uses. `Image Should Contain Template` SHALL keep supporting `orb` and `sift` unchanged.

#### Scenario: sift for movement
- **WHEN** a comparison uses `move_tolerance=5` and `movement_detection=sift`
- **THEN** a deprecation warning is logged once, and moves and changes are judged as with `template`

#### Scenario: sift for template search
- **WHEN** `Image Should Contain Template` is called with `detection=sift`
- **THEN** it behaves as before, without a deprecation warning
