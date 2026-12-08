from pathlib import Path
def get_config():
    return {
        "batch_size":8,
        "num_of_epochs":20,
        "lr":10**-4,
        "seq_len":350,
        "d_model":512,
        "lang_src":"en",
        "lang_tgt":"it",
        "model_folder":"weights",#The folder in which the model is saved
        "model_basename":"tmodel_",#Filename of model
        "preload":None, # In case model crashes during training, it restarts the model 
        "tokenizer_file": "tokenizer_{0}.json",#Tokenizer File acc to each lang
        "experiment_name":"runs/tmodel" # Save the losses
    }
def get_weights_file_path(config,epoch:str):
    model_folder=config["model_folder"]
    model_basename=config["model_basename"]
    model_filename=f"{model_basename}{epoch}.pt"
    return str(Path('.')/model_folder/model_filename)