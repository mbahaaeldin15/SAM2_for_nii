# SAM2 3D NIfTI Segmentation App

A small web app for interactively segmenting 3D medical volumes (NIfTI, `.nii.gz`) with [Segment Anything 2 (SAM2)](https://github.com/facebookresearch/sam2). Access is protected by a login page.

This app was published as part of the scientific work **"<title of the paper>"** by <author 1>, <author 2>, <...> (<journal / conference, year>, <DOI or link>). If you use this software, please cite this work.

**This software is intended for scientific research purposes only. It must not be used for clinical purposes, diagnosis or treatment decisions.**

## Repository structure

```
.
├── example_data/              # put example.nii.gz here (see "Example data")
├── segment-anything-2/        # SAM2, cloned separately (not tracked by this repo)
├── templates/
│   ├── index.html             # the main app (SAM2 on 3D NIfTI data)
│   └── login.html             # login page in front of the app
├── environment.yaml           # conda environment
├── README.md
└── SAM_app_V2.py              # app entry point
```

## Installation

1. Clone this repository and SAM2 into it:

   ```bash
   git clone <your-repo-url>
   cd <your-repo>
   git clone https://github.com/facebookresearch/sam2 segment-anything-2
   ```

2. Create and activate the conda environment:

   ```bash
   conda env create -f environment.yaml
   conda activate <environment-name>   # the name is on the first line of environment.yaml
   ```

3. Install SAM2 from the cloned folder:

   ```bash
   pip install -e ./segment-anything-2
   ```

4. Download a SAM2 checkpoint by following the instructions in the [original SAM2 repository](https://github.com/facebookresearch/sam2) and place it in `segment-anything-2/checkpoints/`. The app uses `sam2_hiera_large.pt` if present, otherwise `sam2.1_hiera_large.pt`.

## Credentials

Users are defined in a JSON file that you create yourself and pass to the app with `--credentials`. **Keep this file outside the repository and never commit it.**

The file is a flat JSON dictionary of username → password:

```json
{
  "alice": "a-strong-password",
  "bob": "another-strong-password"
}
```

Save it, for example, as `~/sam_credentials.json` and restrict access:

```bash
chmod 600 ~/sam_credentials.json
```

- To add, change or remove a user, edit the file and restart the app.
- Passwords are hashed in memory at startup, but the file itself is plain text, so keep it private.

## Example data

The repository does not include an example volume. The app's "load example" function looks for `example_data/example.nii.gz`. To get one:

1. Go to the **Medical Segmentation Decathlon**: <http://medicaldecathlon.com/> (also on the [AWS Open Data registry](https://registry.opendata.aws/msd/)).
2. Download **Task02_Heart** (3D left atrium MRI, 30 volumes, 20 with labels).
3. Extract the archive. The images are in `Task02_Heart/imagesTr/`.
4. Copy one file to the example location:

   ```bash
   cp Task02_Heart/imagesTr/<first-file>.nii.gz example_data/example.nii.gz
   ```

Any other 3D NIfTI file works as well. Other free cardiac MRI sets in NIfTI format include ACDC, M&Ms and MM-WHS.

The Medical Segmentation Decathlon data is released under [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). If you redistribute it, please attribute the authors (Simpson et al., *A large annotated medical image dataset for the development and evaluation of segmentation algorithms*, 2019).

## Usage

```bash
conda activate <environment-name>
python SAM_app_V2.py --credentials ~/sam_credentials.json
```

Optional arguments:

| Argument        | Default    | Description                           |
|-----------------|------------|---------------------------------------|
| `--credentials` | (required) | Path to your credentials JSON file    |
| `--host`        | `0.0.0.0`  | Host to bind to                       |
| `--port`        | `8080`     | Port to run on                        |
| `--debug`       | off        | Run Flask in debug mode               |

Then open `http://localhost:8080`, log in with a user from your credentials file, and load `example_data/example.nii.gz` or upload your own `.nii.gz`.

Segmentation results can be downloaded from the app as a zip package containing the segmentation NIfTI and session metadata.

## Notes

- Start the app from the repository root: the log path is relative to the working directory (the checkpoint is found automatically).
- The server binds to `0.0.0.0` by default, so it is reachable from your network. Use `--host 127.0.0.1` if you only want local access, and put the app behind HTTPS if you expose it.
- Logs are written to `app.log` in the working directory.
- Uploaded files and extracted frames are cached in a `SAM_local_cache` folder next to the repository folder and are cleared on every new upload.

## Acknowledgements

- [SAM2](https://github.com/facebookresearch/sam2) by Meta AI (FAIR)
- [Medical Segmentation Decathlon](http://medicaldecathlon.com/) for the example data

## Disclaimer

This repository, including its code and documentation, was created with the help of AI tools. It has not been validated for clinical use and is provided as is, without warranty. Please review the code and check any segmentation results before relying on them.
