## Overall Design 

So the overall idea is that we need to simulate a scenario where US has enough training data. So we are going to train a model on US data and then see how it generalizes to ES and JP data and the hypothesis is that the teracher distilled models will perform better than random bi encoder models just trained on US data


### Step 0: 
- Prepare and clean the ESCI datset, by the end the data dict should look like: 
  ```` 
  {query_id: id, 
  products : json_list of products which is a concatenation of all the fields of the product,
  gain: ESCI gain values for NDCG,
  etc.}
- We then need to divide this into train val and test for USA, ES,JP
- Devise the prompts for each type of objective, Permutation Gen and Pointwise ESCI labelling and set chat templates. 
- Finalize what metrics will be measure in terms of performance and latency

### Step 1: 
- Setup functions for measuring performance and latency

### Step 2: 
- Fix our primary teacher models to be Llama or Qwen (3B+) chat tuning checkpoints. Run inference on the test sets from each country. 
  - *Inference involves model.generate(), saving restricted softmax probs of all classes as well*

### Step 3: 
- Given the training data of US, pick up a few prompts and add them to be few shot prompts and then re run the inference on the test sets

### Step 4: 
- LORA finetuning of the teacher models on the USA training data
  - Use basic cross entropy for Permutation Gen and Pointwise
  - Use Validation of USA for any hyperparam optimization
- Re run inference on all three test sets

### Step 5: 
- LORA finetuning of the teacher models on the USA training data as well as limited examples from ES and JP markets
  - Use basic cross entropy for Permutation Gen and Pointwise
  - Use Validation of USA, ES and JP for any hyperparam optimization
- Re run inference on all three test sets

### Step 6: 
- Use the best teacher to annotate atleast 5k to 10k samples from the rest of the train set of ES and JP
  - *Inference involves model.generate(), saving restricted softmax probs of all classes as well*
- Split this dataset into train, val and test

### Step 7: 
- Use the distillation dataset to train a multiheaded encoder model that predicts the score and pIrrel using the loss function
  - Tune anything with distilled val set

### Step 8: 
- Use final encoder model to measure metrics on test sets across all 3 locales, on distilled test set

### Step 9: 
- Serve


## Data Hygiene 

Verify no overlaps in train and test and that splits are done at query level and not randomly for good seperation. US, JP, ES -> Train, Test. 
- The Train dataset of US gets split into 70% Train and 30% Validation
- The Train dataset of ES and JP get split into 500 samples Train, rest all held out pseudo Train for distillation
- The Test sets are untouched   