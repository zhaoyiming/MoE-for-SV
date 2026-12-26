from . import runtime

class Config(object):
    # system sets
    USE_CUDA = runtime.USE_CUDA
    RESUME=False

    #  Path
    source_path = str(runtime.ROOT)
    data_path = str(runtime.DATA)
    save_dir = source_path + '/checkpoints/resnet56_origin'

    path_checkpoint = save_dir+"/model.th"  # 断点路径
  


    # Model parameter
    embedding_size =64
    w_base=16
    num_classes = 10

    dataset='cifar10'
    env = 'default'
    backbone = 'resnet56'
    classify = 'softmax'
 


    train_batch_size = 128	  # batch size
    test_batch_size = 128

    optimizer = 'sgd'

    num_workers = 8  # how many workers for loading data
    print_freq = 50
    save_every = 5

    # para_miu=1
    # para_lambda=0.001

    max_epoch = 270
    lr = 1e-1  # initial learning rate
    weight_decay = 5e-4
