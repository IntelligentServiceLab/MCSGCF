import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Run LGCN.")
    parser.add_argument('--weights_path', nargs='?', default='',
                        help='Store model path.')
    parser.add_argument('--Lambda', type=int, default=64,
                        help='choose the degree of the neighbors similiar to themselves')
    parser.add_argument('--alpha1', type=float, default=0.55,
                        help='choose the degree of the neighbors similiar to themselves')
    parser.add_argument('--alpha2', type=float, default=0.5,
                        help='choose the degree of the neighbors similiar to themselves')
    parser.add_argument('--data_path', nargs='?', default='training_dataset/',
                        help='Input data path.')
    parser.add_argument('--proj_path', nargs='?', default='',
                        help='Project path.')
    parser.add_argument('--save_recom', type=int, default=0,
                        help='Whether save the recommendation results.')
    parser.add_argument('--dataset', nargs='?', default='M8210',
                        help='Choose a dataset from given folder')
    parser.add_argument('--pretrain', type=int, default=0,
                        help='0: No pretrain, -1: Pretrain with the learned embeddings, 1:Pretrain with stored models.')
    parser.add_argument('--verbose', type=int, default=1,
                        help='Interval of evaluation.')
    parser.add_argument('--epoch', type=int, default=800,
                        help='Number of epoch.')
    parser.add_argument('--embed_size', type=int, default=256,
                        help='Embedding size.')
    parser.add_argument('--layer_size', nargs='?', default='[256,256,256]',
                        help='Output sizes of every layer')
    parser.add_argument('--batch_size', type=int, default=4096,
                        help='Batch size.')
    parser.add_argument('--regs', nargs='?', default='[1e-3]',
                        help='Regularizations.')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate.')
    parser.add_argument('--cl_reg', type=float, default=2.5e-4,
                        help='Weight of contrastive learning loss (InfoNCE). Set to 0 to disable.')
    parser.add_argument('--ssl_reg', type=float, default=5e-4,
                        help='Weight of implicit supervision loss (coefficient-weighted similarity). Set to 0 to disable.')
    parser.add_argument('--cl_temp', type=float, default=0.25,
                        help='Temperature parameter for contrastive learning.')
    parser.add_argument('--model_type', nargs='?', default='lgcn',
                        help='Specify the name of model (lgcn).')
    parser.add_argument('--adj_type', nargs='?', default='norm_adj',
                        help='Specify the type of the adjacency (laplacian) matrix from {plain, norm, mean}.')
    parser.add_argument('--alg_type', nargs='?', default='lgcn',
                        help='Specify the type of the graph convolutional layer from {rw, rw_single, rw_fixed, rw_single_svd, rw_svd, rw_final, rw_linear}.')

    parser.add_argument('--gpu_id', type=int, default=0,
                        help='0 for NAIS_prod, 1 for NAIS_concat')

    parser.add_argument('--mess_dropout', nargs='?', default='[0.1,0.1,0.1,0.1,0.1]',
                        help='Keep probability w.r.t. message dropout (i.e., 1-dropout_ratio) for each deep layer. ')
    parser.add_argument('--drop_edge',type=float,default=0.95,
                        help="perserve the percent of edges")
    parser.add_argument('--Ks', nargs='?', default='[3,5,10]',
                        help='Output sizes of every layer')
    parser.add_argument('--save_flag', type=int, default=0,
                        help='0: Disable model saver, 1: Activate model saver')

    parser.add_argument('--test_flag', nargs='?', default='part',
                        help='Specify the test type from {part, full}, indicating whether the reference is done in mini-batch')

    parser.add_argument('--report', type=int, default=0,
                        help='0: Disable performance report w.r.t. sparsity levels, 1: Show performance report w.r.t. sparsity levels')

    parser.add_argument('--seed', type=int, default=2025,
                        help='Random seed for reproducibility. Default: 2025')

    parser.add_argument('--tensorboard', type=int, default=1,
                        help='Enable TensorBoard logging. 0: Disable, 1: Enable (Default: 1)')

    # SSL loss exponent parameters
    parser.add_argument('--ssl_coeff_power', type=float, default=3.0,
                        help='Exponent for SSL coefficient (applied after ReLU). Default: 3.0')
    parser.add_argument('--ssl_sim_power', type=float, default=4.0,
                        help='Exponent for SSL similarity (applied after ReLU). Default: 4.0')

    return parser.parse_args()
