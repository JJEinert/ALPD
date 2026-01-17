from roboflow import Roboflow

# Download of all sorts of LP
"""rf_all_LP = Roboflow(api_key='BkI6MFATCEdAZ1w0CdbB', model_format='yolov8')
dataset_all_LP = rf_all_LP.workspace("roboflow-universe-projects").project("license-plate-recognition-rxg4e").version("4").download(location="dataset_all_lps")"""


# Download German LP for fine-tuning
rf_German_LP = Roboflow(api_key='BkI6MFATCEdAZ1w0CdbB')
project = rf_German_LP.workspace("max-mustermann-gmm7j").project("german-license-plates-hptbz")
version = project.version(7)
dataset = version.download("yolov11")
