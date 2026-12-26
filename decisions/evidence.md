# Decision log: evidence entries

<!-- kit:evidence-intro -->
These entries are `evidence`: measurements. They are not in the read path. Scan these rows before
you make a measurement, and read the entries that apply ([Rules](README.md#rules)). An entry that an
accepted entry uses, or that a later measurement replaces, is in [historical.md](historical.md).
<!-- /kit -->

### Evidence

| # | Decision | Status |
|---|----------|--------|
| [37V2](entries/37V2-proposed-fp16-rule-on-a-gpu-ep.md) | A proposed rule for fp16 files on a GPU EP: 20 of 20 runs pass; the rule has no limit for a score, and one control with halved scores passes | evidence |
| [2FS6](entries/2FS6-designed-fp16-comparison-rule.md) | The designed comparison rule for fp16 files on a GPU EP: 20 of 20 runs pass, and each control with halved scores fails | evidence |
| [GPY0](entries/GPY0-fp16-files-do-not-start-on-directml.md) | On `directml`, no fp16 file starts, because of one unused Cast; without it, 10 of 10 start and pass, with one `Mod` node on the CPU EP | evidence |
