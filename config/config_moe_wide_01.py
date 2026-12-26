from . import runtime

class Config(object):
    # system sets
    USE_CUDA = runtime.USE_CUDA
    RESUME=True

    #  Path
    source_path = str(runtime.ROOT)
    data_path = str(runtime.DATA)
    save_dir = source_path + '/checkpoints/resnet56_moe_wide_all_01'

    path_checkpoint = save_dir+"/model.th"  # 断点路径
  



    # Model parameter
    embedding_size =128
    w_base=32
    num_classes = 10

    dataset='cifar10'
    env = 'default'
    backbone = 'resnet56'
    classify = 'softmax'
 


    train_batch_size = 128	  # batch size
    test_batch_size = 128

    optimizer = 'sgd'

    num_workers = 8  # how many workers for loading data
    print_freq = 100
    save_every = 20

    para_miu=0
    para_lambda=0
    # para_miu=1
    # para_lambda=0.1

    max_epoch = 350
    lr = 1e-1  # initial learning rate
    weight_decay = 5e-4
