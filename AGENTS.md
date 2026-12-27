# Instructions for coding agents

Read this before changing anything in this fork (dryob/StrixFold on GitHub and its Forgejo mirror). It applies to all
engine work here; upstream (Shoestring-dev/StrixFold) has its own rules.

## Branches: `main` is the deployed build, work goes to `next`

- **`main` = the build that is deployed.** It points at a commit whose tests passed and that was chosen for deployment:
  the pair runs it, or runs it after the next maintenance window. Do not push, force-push, rebase, merge or open pull
  requests into `main`.
- **`next` = the integration branch.** Open every pull request against `next`: fixes, upstream or other-fork ports,
  tests, CI, docs. Reviewed changes whose checks pass are merged there. `next` may be ahead of `main` by changes that are
  not deployed yet.
- **Who moves `main`, and when:** the operator, when a `next` commit's tests pass and they decide to deploy it. The move
  is a fast-forward to that exact commit, the same commit on both remotes (GitHub and Forgejo), never a force push.
- An issue fixed on `next` is fixed, not deployed. Say which in the issue; it is deployed once `main` contains the fix.

## Which build is running

- `git log -1 main` is the source of the deployed rank executables.
- The executables are built from one commit and staged in a directory named after the commit's first 12 hex digits.
  On each rank host, `readlink /proc/<pid>/exe` of the rank process names the directory it runs from, and `sha256sum` of
  that file can be compared with the build output. Builds from different commits can give a bit-identical rank 1
  executable; then rank 1 may keep running from the older directory, and the rank handshake checks that the two ranks'
  plans agree.
- Host-specific values (addresses, paths, model locations, `my.conf`, `/etc/tier-s/tier-s.env`) are not in this tree,
  and must not be added to it.

## Before you open a pull request

- Run the steps of `.github/workflows/host-ci.yml` that your change touches (Zig 0.17.0 from `.zig-version`); for
  `zig/src/families/dsv41/` or `zig/kernels/hip/` changes also `zig build test-dsv41-hip-host` inside a ROCm image.
  Compare a failing step with the same step on `next` before calling it a regression.
- Say in the pull request whether it changes the rank executables, the launchers/config (`tools/dsv41-hip/`), or tests,
  CI and docs only. A change to the executables reaches the pair only through a maintenance window in which both ranks
  restart; the operator schedules it.
- One fix per pull request, with what you ran and what you did not (no GPU, no pair) stated plainly.
