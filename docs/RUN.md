# Run SymLens v0.3 (Colab GPU in VS Code)

Use a NEW results folder (`runs_v3`): v0.3 changed how images are masked and evaluated, so do not mix with v0.2 runs.

```
Cell 1  from google.colab import drive; drive.mount('/content/drive')
Cell 2  !cp "/content/drive/MyDrive/SymLens/symlens_v0.3.zip" /content/
        !cd /content && unzip -q -o symlens_v0.3.zip
        %cd /content/symlens
        !pip install -q -e ".[dev]" scipy matplotlib
Cell 3  !python -c "import symlens, timm, torch; print('install OK | GPU:', torch.cuda.is_available())"
Cell 4  !python scripts/prepare_data.py --zip "/content/drive/MyDrive/DeepLense_GSoC_Data/dataset.zip" --csv "/content/drive/MyDrive/DeepLense_GSoC_Data/metadata.csv" --out /content/data
Cell 5  !python scripts/audit_orientation.py --data /content/data
Cell 6  !python scripts/run_benchmark.py --preset quick --only-folds 0 --data /content/data --out /content/drive/MyDrive/SymLens/runs_v3
Cell 7  !python scripts/run_benchmark.py --preset quick --data /content/data --out /content/drive/MyDrive/SymLens/runs_v3
Cell 8  !python scripts/make_report.py --data /content/data --runs /content/drive/MyDrive/SymLens/runs_v3 --out /content/drive/MyDrive/SymLens/report_v3
```
* Cell 5 is the data audit: it tells you whether the lens's orientation alone predicts the class.
* Cell 6 is fold 0 only (about 12 to 15 minutes with the 8 configs). Cell 7 finishes the rest (probably 1 to 1.5 hours in total). Re-run Cells 1 to 4 and 7 after a disconnect; finished work is skipped.
* `SKIP equivariant_d4: No module named 'escnn'` is normal (escnn does not install on Colab). That config is skipped.
