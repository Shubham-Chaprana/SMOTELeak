# Original simulation results

The file `original_raw.csv` contains converted simulation
results from:

Demircioglu, A. (2024). ResamplingBias: Revision 1.
Zenodo. https://doi.org/10.5281/zenodo.10890212

Source repository:
https://github.com/aydindemircioglu/ResamplingBias

## License

Creative Commons Attribution 4.0 International (CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

## Provenance

Original file: `simulation/results.dump`

SHA-256:

0d3901241547a2707fa4b085a54e4ab51941ac93802022c5cfbf2e60ec578fa2

The SHA-256 checksums of the simulation results in the
GitHub main archive and the Zenodo Revision1 archive
were verified to be identical.

## Modifications

The original serialized simulation results were converted
to CSV using `tools/prepare_original_results.py`.

All 8,000 attempted simulations are retained, including
7,900 successful comparisons and 100 failed attempts.

The numerical scores were not modified.

The converted original results remain licensed under
CC BY 4.0, independently of the LeakBench software license.

## Independent verification

Download the Revision1 archive from Zenodo and run:

    python tools/prepare_original_results.py PATH_TO_ARCHIVE

To regenerate the comparison statistics and figures:

    python tools/compare_results.py