# Next steps after the first full run (v0.3.1)

Same Cells 1 to 4 as before, but copy `symlens_v0.3.1.zip` instead (Cell 2):

```
!cp "/content/drive/MyDrive/SymLens/symlens_v0.3.1.zip" /content/
!cd /content && unzip -q -o symlens_v0.3.1.zip
%cd /content/symlens
!pip install -q -e ".[dev]" scipy matplotlib
```
Cell 3 (check) and Cell 4 (prepare data) are unchanged.

Cell 5: corrected data audit (seconds)
```
!python scripts/audit_orientation.py --data /content/data
```
Cell 6: two control experiments, added to the SAME results folder (about 40 minutes each, run in one cell, finished work is skipped)
```
!python scripts/run_benchmark.py --preset extra --data /content/data --out /content/drive/MyDrive/SymLens/runs_v3
```
Cell 7: rebuild the report (now covers 9 configs)
```
!python scripts/make_report.py --data /content/data --runs /content/drive/MyDrive/SymLens/runs_v3 --out /content/drive/MyDrive/SymLens/report_v3
```
The pipeline is unchanged from v0.3, so your existing results stay valid and are reused.
