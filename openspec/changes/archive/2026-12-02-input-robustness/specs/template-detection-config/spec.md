# Spec Delta

## ADDED Requirements

### Requirement: Exact template search
`Image Should Contain Template` with `detection=template` SHALL accept a match whose normalized squared difference is within 1e-6 of `threshold`. With `threshold=0.0` it SHALL additionally require that the image region at a candidate position is pixel-identical to the template, checking every position within that tolerance, so float noise from OpenCV neither hides an exact match nor accepts a near-exact one. A failure message SHALL include the raw best match value.

#### Scenario: Exact crop is found
- **WHEN** the template is an exact crop of the image and OpenCV reports a best match value of 2.6e-16
- **THEN** the keyword passes with `threshold=0.0`

#### Scenario: One changed pixel is not exact
- **WHEN** the template differs from the image region by one pixel changed by 4 levels and the match value at that position is 0.0 (as OpenCV 5 reports; simulated in tests)
- **THEN** the keyword fails with `threshold=0.0`

#### Scenario: Reported location of the exact match
- **WHEN** the exact match is not the position with the lowest match value
- **THEN** the keyword reports and draws the exact match's position as integer coordinates

#### Scenario: Tolerant search unaffected
- **WHEN** `threshold=0.1` is given
- **THEN** a match is accepted when the best match value is at most 0.1 plus 1e-6, without a pixel check
