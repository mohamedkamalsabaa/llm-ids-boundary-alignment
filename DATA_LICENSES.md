# Data sources, attribution and redistribution

This notice accompanies the research artifact for *When Robustness Metrics Mislead*. It identifies the underlying datasets, the copies used by the authors and the changes made for this study. The [project MIT license](LICENSE) covers the authors' software. Each dataset retains the terms below. Keep these credits and links with copies of the relevant samples, including standalone archives. No endorsement by the data providers is implied.

## Files and transformations

The three samples below each contain 10,000 rows, balanced by binary class and split into 6,000 training, 2,000 validation and 2,000 test records. Multiple copies of the N-BaIoT split serve different verification steps. They represent one sample.

| Dataset | Included material | Changes by the study |
| --- | --- | --- |
| N-BaIoT | `representation_audit/results/verified_split.npz`, corresponding copies under `followup_experiments/inputs/` and `preprocessing_sensitivity/inputs/collision_inputs/`, plus selected source-precision rows and derived arrays | Sampled rows, binary labels, 115 numerical fields converted to float32 for the reference split. Additional outputs include the 300 parsed float64 rows, feature subsets, text, token IDs, masks, modified inputs and group assignments. |
| CICIoT2023 | `preprocessing_sensitivity/results/CICIoT2023_new_split.npz` and associated group assignments | Independently sampled for the preprocessing audit, recoded labels, retained 46 numerical fields and recorded source-row identifiers. |
| RT-IoT2022 | `preprocessing_sensitivity/results/RT-IoT2022_new_split.npz` and associated group assignments | Independently sampled for the preprocessing audit, recoded labels, excluded the row counter, protocol and service fields, retained 81 numerical fields and recorded source-row identifiers. |

The two independent samples use float32 features. The preprocessing rule maps missing numeric values to zero and infinities to signed 1,000,000. See the [source CSV inventory](representation_audit/results/source_manifest.json), [sample provenance](preprocessing_sensitivity/results/data_provenance.json) and [audit notebook](preprocessing_sensitivity/audit_three_corpora.ipynb) for fingerprints and procedures.

## N-BaIoT

Yair Meidan, Michael Bohadana, Yael Mathov, Yisroel Mirsky, Dominik Breitenbacher, Asaf Shabtai and Yuval Elovici (2018). [Detection of IoT Botnet Attacks N-BaIoT](https://doi.org/10.24432/C5RC8J). UCI Machine Learning Repository, dataset 442. [Research paper](https://doi.org/10.1109/MPRV.2018.03367731).

The [UCI record](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) licenses the underlying data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study used [Kashif Naveed's Kaggle distribution](https://www.kaggle.com/datasets/mkashifn/nbaiot-dataset), which identifies UCI as the source and shows the license field as “Unknown”. The permission relied on here is UCI's for the underlying data. No separate rights in the uploader's packaging are claimed.

## RT-IoT2022

B. S. Sharmila and Rohini Nagapadma (2023). [RT-IoT2022](https://doi.org/10.24432/C5P338). UCI Machine Learning Repository, dataset 942. [Research paper](https://doi.org/10.1186/s42400-023-00178-5). The [UCI record](https://archive.ics.uci.edu/dataset/942/rt-iot2022) and [supplejade's Kaggle distribution](https://www.kaggle.com/datasets/supplejade/rt-iot2022real-time-internet-of-things) specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

For both UCI datasets, retain attribution, the license link, applicable notices and change information. Indicate any further modifications. The [CC BY 4.0 legal terms](https://creativecommons.org/licenses/by/4.0/legalcode.en) include a warranty disclaimer and prohibit additional restrictions on the licensed uses.

## CICIoT2023

Cite both the dataset and its paper when using or redistributing CIC data, as required by the [Canadian Institute for Cybersecurity dataset policy, Common questions](https://www.unb.ca/cic/datasets/).

- **Dataset** — Canadian Institute for Cybersecurity, University of New Brunswick. [CIC IoT Dataset 2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html), 2023.
- **Paper** — Euclides Carlos Pinto Neto, Sajjad Dadkhah, Raphael Ferreira, Alireza Zohourian, Rongxing Lu and Ali A. Ghorbani (2023). [CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment](https://doi.org/10.3390/s23135941). *Sensors* 23(13), 5941.

CIC permits redistribution in any form with both citations. The independent sample is from [HIMADRI07 on Kaggle](https://www.kaggle.com/datasets/himadri07/ciciot2023), whose data card identifies MIT as the license. The MIT permission notice below is included for any applicable contributions by the distributor. The original CIC citation condition still applies.

The authors identify [Ioannis Panopoulos's CICIoT2023-1M](https://www.kaggle.com/datasets/ioannispan/ciciot2023-1m) as the source for the historical model experiments. Its current data card links to [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The historical version and sampled-row fingerprints were not retained. The 1M source CSV is not shipped. It is distinct from the preprocessing sample described above.

### MIT permission notice for the HIMADRI07 distribution

Source credit belongs to HIMADRI07 for any applicable contributions to the Kaggle distribution. No separate copyright line was supplied in the data card. The following MIT terms are reproduced from the project's existing standard license text.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
