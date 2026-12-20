# Reference checkout

`reference/vulkano/` is a local, read-only checkout of the upstream vulkano repository used while
designing Vitrona. It is **not committed to this repository** (MIT/Apache-2.0, see the upstream
LICENSE files). To recreate it:

```bash
mkdir -p reference && cd reference
git clone --depth 1 https://github.com/vulkano-rs/vulkano.git
git -C vulkano fetch --depth 1 origin eefd3cb50e67e8ca2fa4780aa62a6ef7f5f593f8
git -C vulkano checkout eefd3cb50e67e8ca2fa4780aa62a6ef7f5f593f8
```

Vitrona does not copy vulkano source code; it only borrows high-level architecture ideas
(device-owned resources via `Arc`, render pass/pipeline/descriptor abstractions).
