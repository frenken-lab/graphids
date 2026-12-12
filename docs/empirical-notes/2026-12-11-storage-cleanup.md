# Retired cache cleanup — December 11, 2026

The user requested obsolete data removal near the shared 1 TiB filesystem limit.
GraphIDS occupied about 892 GiB; the filesystem reported 939 GiB used overall.

Removed 282 derived `processed/data_*.pt` snapshot/temporal tensors and 43
completion markers from `cache/v10.0.0`. These retired materializations consumed
431.39 GiB. Active event caches use a separate experiment directory, and active
code/configuration does not reference this retired cache version. The historical
October 16 source archive checksum was verified before deletion.

Preserved 473 other files in place: cache/split metadata, vocabularies, tensor
hash sidecars, feature scalers and discovery artifacts. A compact metadata copy
and per-file deletion receipt are retained at:

```text
/users/PAS2022/rf15/graphids-cleanup-audits/20261211T171347Z/
  cleanup.json
  retained-cache-metadata.tar.gz
```

The receipt records sizes, allocated blocks, inode/modification identities,
available historical tensor checksums and retained-file hashes. Deleted tensors
were not moved elsewhere. Retired experiments now require rebuilding derived
caches from original inputs with archived source; completion markers were removed.

Raw recordings, manifests/clock repairs, active event caches, checkpoints,
experiment predictions/results, MLflow metadata and publication evidence remain.
Deletion does not clear historical use or create independent evaluation data.

Freed **431.39 GiB of allocated storage**. Immediately afterward the filesystem
reported **508 GiB used, 517 GiB available, 50% utilization**. Subsequent comparison
jobs may increase usage; their prediction retention is bounded.
