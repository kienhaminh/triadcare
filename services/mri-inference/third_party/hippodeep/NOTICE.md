# Vendored third-party code: hippodeep

Source: https://github.com/bthyreau/hippodeep_pytorch
Author: Benjamin Thyreau
Paper: Thyreau et al., "Segmentation of the hippocampus by transferring algorithmic knowledge for
large cohort processing", Medical Image Analysis, 2018.
http://dx.doi.org/10.1016/j.media.2017.11.004

License: MIT (as declared on the source repository's GitHub page; the MRA model specifically carries
an additional attribution clause per the repository's own documentation). No standalone `LICENSE` file
ships in the upstream repository as of the commit vendored here — this NOTICE records the license
terms as stated by the repository's own metadata/README rather than asserting a license text we
cannot quote verbatim.

Vendored verbatim (`hippodeep.py`, `torchparams/*.pt`, `README.md`) rather than pulled as a live git
dependency, to keep this project's build reproducible independent of the upstream repository's future
availability (a small, single-maintainer repository at the time of vendoring).

No modifications have been made to the vendored files. This project's own code that calls into
`hippodeep.py` lives in sibling files under `services/mri-inference/` (`hippodeep_runner.py`,
`mcp_server.py`), not in this directory.
