# Double-blind and compliance checklist

| Check | Status | Evidence |
|---|---|---|
| Author names, affiliations, emails removed | Pass | Anonymous PDF; release has no author block. |
| No institution or funder acknowledgement | Pass | No acknowledgements in paper or package. |
| No absolute local paths in released text | Pass | Paths sanitized in code defaults, results and cards. |
| No real device serial or absolute dates | Pass | Removed from public profile and cards. |
| No real container, vessel, B/L, supplier or claim IDs | Pass | Synthetic registers only; real anchor has no crosswalk. |
| Synthetic rows labelled | Pass | `synthetic = true` in every series/reading row. |
| Real anchor not redistributed | Pass | Raw CSV excluded; aggregate profile only. |
| Licence and acceptable use stated | Pass | `LICENSE-CODE`, `LICENSE-DATA`, `TERMS.md`. |
| Full-corpus reproduction route | Pass | Seed, config, generator and labels included. |
| Sample corpus self-contained | Pass | 40 series with readings, labels, links and bands. |
| Hash manifest | Pass | `hashes/SHA256SUMS.txt`. |
| No causal or deployment claim | Pass | Paper and datasheet state limits. |

## Residual risks

- The 40-series sample is a smoke test, not a representative subset.
- The public profile still contains aggregate run counts and autocorrelation;
  these are necessary for calibration and do not identify the shipment.
- The release location must remain anonymous during review. Do not add a
  personal repository URL, DOI or institutional landing page before the
  decision.
