# Publishing this repository and getting the DOI

**The licence is decided and the file is final** — MIT for the code, CC BY 4.0 for the
data. Nothing left to confirm. Four steps, about fifteen minutes. **The order matters** — step 3 before step 4, or the
release will not be archived and you will have to cut a second one.

Everything below runs on your own machine, in the folder containing this file. I could not
run it from the session: it is allowed to create only private repositories and only inside
a fixed, pre-approved set, and `zenodo.org` is blocked by its network policy.

---

## Before you start

Confirm the archive is complete. This must print **"Complete"** — if it does not, the
prediction folders are missing and the repository will not match what the paper promises.

```bash
python3 check_release.py
```

Expected: `data/preds/` holds 1,296 `.npz` files and `data/rev9/results/preds/` holds
8,424. Together about 114 MB. The whole repository is roughly 128 MB, which is well inside
GitHub's limits — no single file is anywhere near the 100 MB ceiling.

---

## Step 1 — Create the repository and push

```bash
gh auth login                               # if not already signed in

git init
git branch -M main
git add .
git commit -m "Experiment code, data and verification scripts for Leave the Gaps"

gh repo create leave-the-gaps --public --source=. --remote=origin --push
```

If you would rather create it in the browser: make a new **public** repository called
`leave-the-gaps` with no README, licence or .gitignore, then

```bash
git remote add origin https://github.com/abdulkadirgedow/leave-the-gaps.git
git push -u origin main
```

The push moves about 128 MB, so give it a few minutes.

**It must be public.** Zenodo's GitHub integration will not list a private repository.

---

## Step 2 — Check it looks right

Open `https://github.com/abdulkadirgedow/leave-the-gaps` and confirm:

- `README.md` renders, and `EVIDENCE.md` is linked from it
- GitHub shows a **"Cite this repository"** button on the right — that comes from
  `CITATION.cff`, and it means the file parsed correctly
- The licence shows as MIT

---

## Step 3 — Connect Zenodo, and switch this repository on

These are **two separate actions**. Connecting your account does not enable the
repository, and this is the most common reason a release is never archived.

1. Go to <https://zenodo.org> and **Log in with GitHub**. Authorise it.
2. Click your name (top right) → **GitHub**.
3. Find `abdulkadirgedow/leave-the-gaps` in the list and flip its switch to **On**.
   If it is not listed, press **Sync now** — Zenodo only sees public repositories.

The switch must be green **before** you do step 4.

---

## Step 4 — Cut the release

Only now. Zenodo archives releases created *after* the switch is on; it cannot
retroactively capture an earlier one, and it cannot reserve a DOI in advance.

```bash
gh release create v1.0.0 \
  --title "v1.0.0 — artefacts accompanying the submitted manuscript" \
  --notes "Experiment code, row-level predictions for all 38,232 evaluations, split indices, environment record and generated statistical tables for *Leave the Gaps: Deployment-Time Missingness and the Hidden Cost of Imputation in Tabular Foundation Models*.

Verification: 35 of 35 artefacts named in Appendix E are present; 46 of 46 numbers quoted in the running text agree with the released data; the decomposition is additive with residual exactly 0; an independent re-derivation of the statistical analysis agrees to 7e-13. Run check_release.py and the scripts in code/analysis/ to reproduce these checks."
```

Or use **Releases → Draft a new release** in the browser, tag `v1.0.0`.

---

## Step 5 — Collect the DOI

Within a minute or two, Zenodo creates the record. Go back to Zenodo → **GitHub** → click
the repository. You will see **two** DOIs:

| | What it is | Use it for |
|---|---|---|
| **Concept DOI** | always resolves to the newest version | **the manuscript** |
| Version DOI | pins `v1.0.0` specifically | anywhere you must cite this exact snapshot |

Use the **concept DOI** in the paper, so the link stays valid if you release a v1.0.1
after review.

---

## Step 6 — Put it in the manuscript

Two placeholders appear twice each in `sn-article.tex`, in the Data availability and Code
availability statements:

```
[repository URL to be inserted]   →  https://github.com/abdulkadirgedow/leave-the-gaps
[archive DOI to be inserted]      →  10.5281/zenodo.XXXXXXX        (the concept DOI)
```

Then add the DOI to `CITATION.cff` in the repository as well:

```yaml
doi: 10.5281/zenodo.XXXXXXX
```

and push that one-line change. It does not need a new release.

---

## If something goes wrong

**The repository is not listed in Zenodo.** It is private, or the list is stale. Make it
public, then press **Sync now**.

**The release happened but no Zenodo record appeared.** The switch was off when you
released. Turn it on and cut `v1.0.1`; the v1.0.0 tag stays, harmlessly.

**The push is rejected for size.** Nothing here approaches GitHub's 100 MB per-file limit.
If you hit a total-size warning, the prediction folders are the bulk — but leave them in,
because the paper's Data availability statement promises them.
