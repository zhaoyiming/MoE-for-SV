from . import runtime

class Config(object):
    # system sets
    USE_CUDA = runtime.USE_CUDA
    RESUME=False

    #  Path
    source_path = str(runtime.ROOT)
    data_path = str(runtime.DATA)
    save_dir = source_path + '/checkpoints/resnet56_moe_wide_all_001'

    path_checkpoint = save_dir+"/model.th"  # 断点路径
    basenet_checkpoint = save_dir+"/model_basenet.th"  # 断点路径
    moe_checkpoint = save_dir+"/model_moe.th"  # 断点路径



    # Model parameter
    embedding_size =128
    w_base=32
    num_classes = 10

    dataset='cifar10'
    env = 'default'
    backbone = 'resnet56'
    classify = 'softmax'
 


    train_batch_size = 1	  # batch size
    test_batch_size = 1

    optimizer = 'sgd'

    num_workers = 8  # how many workers for loading data
    print_freq = 100
    save_every = 20

    para_miu=1
    para_lambda=0.01

    max_epoch = 270
    lr = 1e-1  # initial learning rate
    weight_decay = 5e-4
