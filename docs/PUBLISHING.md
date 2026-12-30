# Publication and data policy

The research release contains Python source, tests, setup and experiment scripts, academic documentation, and a small set of aggregate research outputs. The objective is to make the methodology understandable and inspectable while keeping large or machine-specific artefacts out of Git.

The following are kept outside the published repository: original raw OHLCV, historical archive downloads, local virtual environments, frozen neural network weights, individual decision traces, full generated report directories, local checkpoint archives, exchange or Git credentials, and editor or university Git configuration.

The version tag describes the research release, rather than changing the package's inherited internal version. The underlying source associated with the frozen evaluation is not reformatted or renamed simply to make it look like a new software version. Such changes would invalidate recorded source hashes.

The release comparison includes the unsuccessful reserved historical evaluation. None of the figures are forecasts. A later attempt to improve them must be reported on a separately defined independent evaluation period.

## Release review

1. Verify that the source copied into the release matches the original, including scripts used to freeze and evaluate the model.
2. Verify the published result table and dashboard against the recorded report.
3. Inspect the file list and source for private identifying paths, secrets, credentials and third-party material. An automated scan is only a preliminary check.
4. Run the test suite in a clean environment and review the CI result.
5. Review the intended licensing terms for code, dependencies and data-derived outputs before making the repository public.
6. Tag the reviewed commit as the research baseline. Maintain subsequent development on a separate branch.

No credentials or original trading datasets are necessary to inspect the included aggregate historical result. Market data can be regenerated from the source in accordance with the relevant provider's terms. No licence grant is implied by this documentation; the repository owner must select an appropriate licence before inviting reuse.
