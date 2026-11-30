# Release readiness checklist

- [ ] Set the new package version and update the changelog and installation examples. Preview the PyPI description from the built metadata.
- [ ] Check the wheel and source distribution with `python scripts/check_distribution.py` to verify their license scope and exclusion of the legacy research materials.
- [ ] Verify the complete pull request matrix, package build, numerical benchmarks and Python research reproduction. Record the exact checked revision.
- [ ] After merging, wait for the push CI run on `main` to pass for the release commit. Create a new tag `v<version>` pointing to that commit and publish the GitHub release.
- [ ] Run the Trusted Publishing workflow from `main` with that tag. It checks the version, ancestry and exact source commit's successful push CI before building and publishing.
- [ ] Install the exact new version in a clean environment, run a CLI example, and verify PyPI publish attestations for the wheel and source distribution.
- [ ] Record which environments and workflows were verified, including whether the independent MATLAB run took place.
