# CI workflow (manual install)

`ci/github-workflow.yml` holds the CI definition (build, tests, e2e, edge
package, frontend build, cloud smoke).

It is kept outside `.github/workflows/` on purpose: the bot token used by this
delivery cannot push workflow files (GitHub requires the `workflow` scope). A
maintainer with that scope should install it with:

```bash
mkdir -p .github/workflows && cp ci/github-workflow.yml .github/workflows/ci.yml
```

All jobs call the same commands documented in README.md, so they can be run
locally without CI.
