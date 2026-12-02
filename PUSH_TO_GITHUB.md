# Publish `leakage-aware-chla` in 5 minutes

**Repo name:** `leakage-aware-chla`
**Description:** `Chlorophyll-a retrieval from Sentinel-2 MSI reflectance with five leakage-audited validation designs`

---

## 1 — Create the empty repository

<https://github.com/new>

| Field | Value |
|---|---|
| Repository name | `leakage-aware-chla` |
| Description | paste the line above |
| Visibility | Public |
| Add README / .gitignore / license | **leave all three unticked** |

All three files already exist here. A pre-filled repo makes the first push fail.

---

## 2 — Push

```bash
git remote add origin https://github.com/bonyad1991/leakage-aware-chla.git
git push -u origin main
```

Done. Four commits, 8 files, ~440 KB.

---

## 3 — Set the topics (30 seconds, highest-value step)

Repo page → gear icon next to **About** → paste:

```
chlorophyll-a   sentinel-2   remote-sensing   machine-learning
data-leakage   spatial-cross-validation   conformal-prediction
water-quality   inland-waters   shap
```

Without topics the repository does not appear in GitHub search. This is what
makes the name `leakage-aware-chla` actually pay off — people searching
"data leakage" in remote sensing will find it.

---

## 4 — Fill the science placeholders

`CITATION.cff` still contains `<SURNAME>`, `<GIVEN NAME>`, `<AFFILIATION>`,
`<ORCID>`, `<PAPER TITLE>`, `<YEAR>`, `<DOI>`.
Edit in place on GitHub (pencil icon) — one commit, no local clone needed.

---

## 5 — Tag the release

```bash
git tag -a v1.0.0 -m "First public release"
git push origin v1.0.0
```

Then **Releases → Draft a new release → v1.0.0 → Publish**.

For an automatic citable DOI, connect the repo at
<https://zenodo.org/account/settings/github/> **before** publishing the release.

---

## What CI checks on every push

`.github/workflows/ci.yml` runs on **Ubuntu + Windows + macOS**, **Python 3.10 + 3.12**:

1. `pip install -r requirements.txt`
2. byte-compile the module
3. import it and assert the public API — nothing executes on import
4. `--dry-run` — proves configuration resolves with no data present
5. grep for review-process vocabulary and stale brand names

First run ≈ 4 minutes. A green tick appears on the repository page.

---

## Why the module still says `GLORIA` in places

The default data path is `data/GLORIA/` and the ID column is `GLORIA_ID`,
because those are the **actual names inside the published download**. Renaming
them would break the moment someone unzips the database.

The brand is `leakage-aware-chla`; the data contract is the dataset's own names.
That is the correct separation, and it is what a reviewer expects to see.

---

## Troubleshooting

| Message | Cause | Fix |
|---|---|---|
| `remote contains work that you do not have` | README was ticked | `git pull --rebase origin main`, then push |
| `Authentication failed` | password instead of token | Settings → Developer settings → Personal access tokens → use as password |
| `src refspec main does not match any` | local branch is `master` | `git branch -M main`, then push |

---

## What stays out of the repo

`data/` and `outputs/` are gitignored. The in-situ database is multi-GB and
licence-restricted; the ESA spreadsheet is ESA property. The README states
exactly where to obtain both.

For a journal data-availability statement:

* **code** → GitHub, tagged `v1.0.0`
* **processed tables** (CSV, a few MB) → Zenodo, DOI minted
* **raw imagery / database** → cited, not redistributed
