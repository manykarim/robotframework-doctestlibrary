# Spec Delta

## MODIFIED Requirements

### Requirement: Coordinate mask editing with unit/DPI fidelity
Coordinate masks SHALL be drawable by drag, adjustable via handles and synced numeric fields, with a unit selector. The stored value SHALL remain in the user's chosen unit; conversion SHALL happen for display only, using the rendering DPI from the comparison sidecar. The DPI SHALL be displayed prominently for rendered documents (PDF, PCL 5, PCL XL, PostScript) and whenever a physical unit (mm, cm, pt) is selected.

#### Scenario: Millimetre mask displays correctly
- **WHEN** a user creates a 25.4 mm wide mask on a page whose sidecar DPI is 200
- **THEN** the canvas rectangle is 200 px wide, and the saved JSON stores `width: 25.4, unit: "mm"`

#### Scenario: Pixel masks on a screenshot
- **WHEN** a user edits pixel masks for a web screenshot comparison
- **THEN** no DPI is shown, and selecting mm shows the DPI used for the conversion
