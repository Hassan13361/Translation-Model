# This code creates a wordlevel tokenizer and trains it
import torch
import torch.nn as nn
from torch.utils.data import random_split,DataLoader,Dataset
from dataset import BilingualDataset,casual_mask
from model import build_transformer
from datasets import load_dataset

import warnings
from tqdm import tqdm
from config import get_weights_file_path,get_config

from tokenizers import Tokenizer
from tokenizers.models import WordLevel # Type of Tokenizer
from tokenizers.trainers import WordLevelTrainer #Trainer to create the vocab
from tokenizers.pre_tokenizers import Whitespace #For splitting the words

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

# this function takes the inputs of encoder and decoder and makes sure that encoder is computed once
# and decoder is computed again and again for the next token
def greedy_decode(model, source,source_mask,tokenizer_src,tokenizer_tgt,max_len,device):
    sos_token=tokenizer_tgt.token_to_id('[SOS]')
    eos_token=tokenizer_src.token_to_id('[EOS]')

    # Precompute the encoder output and reuse it for every token we get from the decoder

    encoder_output=model.encode(source,source_mask,)

    decoder_input=torch.empty(1,1).fill_(sos_token).type_as(source).to(device)
    while True:
        if decoder_input.size(1)==max_len:
            break

        #Build mask for the target (decoder_input)
        decoder_mask=casual_mask(decoder_input.size(1)).type_as(source_mask).to(device)

        #Calculate the Output
        out = model.decode(decoder_input,source_mask,decoder_mask,encoder_output)

        #Get the next token
        probs=model.project(out[:,-1])
        #Select the token with the max probability(bcz it is the greedy search)
        _, next_word=torch.max(probs,dim=1)

        decoder_input=torch.cat([decoder_input,torch.empty(1,1).type_as(source).fill_(next_word.item()).to(device)],dim=1)
        if next_word==eos_token:
            break

    return decoder_input.squeeze(0)

def run_validation(model,validation_ds,tokenizer_src,tokenizer_tgt,max_len,device,print_msg,global_state,writer,num_of_examples=2):
    model.eval()
    count=0
    source_texts=[]
    expected=[]
    predicted=[]
    #size of the ctrl window(just use a default value)
    console_width=50

    with torch.no_grad():
        for batch in validation_ds:
            count+=1
            encoder_input=batch['encoder_input'].to(device) #(1,seq_len)
            encoder_mask=batch['encoder_mask'].to(device)  #(1,1,1,seq_len)

            assert encoder_input.size(0)==1

            model_out=greedy_decode(model,encoder_input,encoder_mask,tokenizer_src,tokenizer_tgt,max_len,device)
            source_text=batch['src_text'][0]
            target_text=batch['tgt_text'][0]
            model_out_text=tokenizer_tgt.decode(model_out.detach().cpu().numpy())

            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            print_msg('-'*console_width)
            print_msg(f'SOURCE: {source_text}')
            print_msg(f'TARGET: {expected}')
            print_msg(f'PREDICTED: {predicted}')
            print_msg('-'*console_width)

            if count==num_of_examples:
                break


    source_text=[]
def get_all_sentences(ds,lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config,ds,lang):
    #Given the language it will create tokenizer english or italien
    tokenizer_path=Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer=Tokenizer(WordLevel(unk_token="[UNK]")) #UNK:Unknown. Tokenizer will use it if it does not find a word in its vocab
        tokenizer.pre_tokenizer=Whitespace() #Telling the tokenizer to split by whitespace
        trainer=WordLevelTrainer(special_tokens=["[UNK]","[PAD]","[SOS]","[EOS]"],min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds,lang),trainer=trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer=Tokenizer.from_file(str(tokenizer_path))
    return tokenizer

def get_ds(config):
    ds_raw = load_dataset('Helsinki-NLP/opus_books',f"{config['lang_src']}-{config['lang_tgt']}",split='train')

    #Build Tokenizer
    tokenizer_src=get_or_build_tokenizer(config,ds_raw,config['lang_src'])
    tokenizer_tgt=get_or_build_tokenizer(config,ds_raw,config['lang_tgt'])

    # Keep 90% for training and 10% for validation
    train_ds_size=int(0.9*len(ds_raw))
    val_ds_size=len(ds_raw)-train_ds_size
    train_ds_raw,val_ds_raw=random_split(ds_raw,[train_ds_size,val_ds_size])

    #Creaing BilingualDataset of the both train and val data
    train_ds=BilingualDataset(train_ds_raw,tokenizer_src,tokenizer_tgt,config['lang_src'],config['lang_tgt'],config['seq_len'])
    val_ds=BilingualDataset(val_ds_raw,tokenizer_src,tokenizer_tgt,config['lang_src'],config['lang_tgt'],config['seq_len'])

    max_len_src=0
    max_len_tgt=0

    for item in ds_raw:
        src_ids=tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids=tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        max_len_src=max(max_len_src,len(src_ids))
        max_len_tgt=max(max_len_tgt,len(tgt_ids))

    print(f'Max length of the src_sentence:{max_len_src}')
    print(f'Max length of the tgt_sentence:{max_len_tgt}')

    train_dataloader=DataLoader(train_ds,batch_size=config['batch_size'],shuffle=True)
    val_dataloader=DataLoader(val_ds,batch_size=1,shuffle=True)

    return train_dataloader,val_dataloader,tokenizer_src,tokenizer_tgt

def get_model(config,vocab_src_len,vocab_tgt_len):
    model=build_transformer(vocab_src_len,vocab_tgt_len,config['seq_len'],config['seq_len'],config['d_model'])
    return model

def train_model(config):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using Device: ",device)
    Path(config['model_folder']).mkdir(parents=True,exist_ok=True)

    train_dataloader,val_dataloader,tokenizer_src,tokenizer_tgt=get_ds(config)
    model=get_model(config,tokenizer_src.get_vocab_size(),tokenizer_tgt.get_vocab_size()).to(device)

    writer=SummaryWriter(config['experiment_name'])

    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],eps=1e-8)

    initial_epoch=0
    global_step=0
    if config['preload']:
        model_filename=get_weights_file_path(config,config['preload'])
        print(f"Preloading model {model_filename}")
        state=torch.load(model_filename)
        initial_epoch= state['epoch']+1
        optimizer.load_state_dict(state('optimizer_state_dict'))
        global_step= state['global_step']

    loss_fn=nn.CrossEntropyLoss(ignore_index=tokenizer_src.token_to_id('[PAD]'),label_smoothing=0.1)

    for epoch in range(initial_epoch,config['num_of_epochs']):

        batch_iterator=tqdm(train_dataloader,desc=f'processing epoch {epoch:02d}')
        for batch in batch_iterator:
            model.train()

            encoder_input=batch['encoder_input'].to(device) #(B,seq_len)
            decoder_input=batch['decoder_input'].to(device) #(B,seq,len)
            encoder_mask=batch['encoder_mask'].to(device)  #(B,1,1,seq_len)
            decoder_mask=batch['decoder_mask'].to(device)  #(B,1,seq_len,seq_len)

            encoder_output=model.encode(encoder_input,encoder_mask)
            decoder_output=model.decode(decoder_input,encoder_mask,decoder_mask,encoder_output)
            proj_output=model.project(decoder_output)

            label=batch['label'].to(device)

            loss=loss_fn(proj_output.view(-1,tokenizer_tgt.get_vocab_size()),label.view(-1))
            batch_iterator.set_postfix({f"loss":f"loss.item():6.3f"})

            writer.add_scalar('train_loss',loss.item(),global_step)
            writer.flush()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            global_step+=1

        run_validation(model,val_dataloader,tokenizer_src,tokenizer_tgt,config['seq_len'],device,lambda msg:batch_iterator.write(msg),global_step,writer)
        
        model_filename=get_weights_file_path(config,f"{epoch:02d}")
        torch.save({
            'epoch':epoch,
            'model_state_dict':model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'global_step':global_step
        },model_filename)

if __name__=='__main__':
    warnings.filterwarnings('ignore')
    config=get_config()
    train_model(config)