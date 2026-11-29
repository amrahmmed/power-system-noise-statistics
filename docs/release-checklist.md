# Release readiness checklist

This checklist is for the maintainer's first public release, not evidence of completed tasks.

- [ ] Confirm rights to original research assets and any coauthored material before expanding the license scope.
- [x] Add MIT license and scope for the new package only; keep legacy research files excluded.
- [ ] Verify the latest pull request's complete test matrix, package build and research reproduction jobs.
- [ ] Review actual benchmark outputs and numerical tolerances; document any differences.
- [ ] Verify the original MATLAB workflow separately or explicitly mark it unverified.
- [ ] Confirm the README installation instructions work from a clean clone.
- [ ] Review package metadata, version, project name availability and distribution contents.
- [x] Add software citation metadata, distinct from the original research report.
- [ ] Check original report author attribution before any change to its licensing or citation.
- [ ] Review and merge the pull request, then create a tag and release notes for the reviewed commit.
- [ ] Publish to a package index only after licensing, name availability and account authorization are confirmed.
- [ ] Invite independent users to reproduce the examples; track only genuine feedback and adoption.

Do not present the repository as an established or widely used open-source project solely because it is publicly visible or has a polished README.
