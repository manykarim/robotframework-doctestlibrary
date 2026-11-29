# Spec Delta

## ADDED Requirements

### Requirement: Renderer version is recorded
Every render or conversion of a `.pcl` or `.ps` document SHALL log the renderer (Ghostscript or GhostPCL) and its version. When a PDF produced by an earlier print-job conversion is compared with a print job, and the PDF names a different Ghostscript version than the renderer now in use, the comparison SHALL log a warning naming both versions. The warning SHALL NOT change the result.

#### Scenario: Version in the log
- **WHEN** `Compare Images` renders a `.pcl` document
- **THEN** the log names GhostPCL and its version

#### Scenario: Baseline from another renderer version
- **WHEN** a PDF whose producer is `GPL Ghostscript 9.56.1` is compared with a print job rendered by version 10.08.0
- **THEN** a warning names 9.56.1 and 10.08.0, and the comparison result is unaffected

#### Scenario: Ordinary PDF reference
- **WHEN** a PDF not produced by Ghostscript is compared with a print job
- **THEN** no version warning is logged
