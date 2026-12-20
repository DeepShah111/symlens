# Rebuild the report with the paired comparisons (v0.3.4). About 3 minutes, no training.

```
Cell 1  from google.colab import drive; drive.mount('/content/drive')
Cell 2  !cp "/content/drive/MyDrive/SymLens/symlens_v0.3.4.zip" /content/
        !cd /content && unzip -q -o symlens_v0.3.4.zip
        %cd /content/symlens
        !pip install -q -e ".[dev]" scipy matplotlib
Cell 3  !python scripts/prepare_data.py --zip "/content/drive/MyDrive/DeepLense_GSoC_Data/dataset.zip" --csv "/content/drive/MyDrive/DeepLense_GSoC_Data/metadata.csv" --out /content/data
Cell 4  !python scripts/make_report.py --data /content/data --runs /content/drive/MyDrive/SymLens/runs_v3 --out /content/drive/MyDrive/SymLens/report_v3
```
Then open `report_v3/RESULTS.md` (section "Pre-specified paired comparisons") and send it to me.
The training code is unchanged, so your finished runs are reused as they are.
