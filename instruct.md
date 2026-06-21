<!-- 这是SeSDF论文的官方实现。
根目录下有sesdf的论文pdf，你可以阅读，结合项目代码，理清sesdf做了什么，数据流是什么。

将对数据流的描述，结合伪代码（所有涉及的变量都要注明数据规模），写成一份说明（markdown格式），存储在根目录下的文件explaintion.md中 -->


<!-- 通过刚才的对话，该项目在multi-view部分处理多视角时存在冗余，询问点复制了num_view份，smpl 复制了 num_view份，然后两者都进行了基于视角的旋转，然后计算num_view份 sdf 和 smpl feat，这是完全重复的，尤其是smpl sdf值，num_view份会完全相等，因为两个都旋转等于没旋转。而重复计算sdf值十分耗费算力，3d encode同理。 我现在需要你更改代码，消除冗余。
1. 输入进网络的smpl顶点和面片只保留一份，送入一个smpl处理得到一个3d特征体，询问点以 n 3 规模和 smpl 计算sdf，和3d特征体进行index，得到 n 13 的 d_prime 和 n c的 3d特征。 这两个特征后续不参与视角融合，而是和多视角融合后的2d特征concat成为最终特征。
2. 询问点复制num_view份，分别投影到num_view个2d特征图进行index得到 v n c，然后利用遮挡可见性进行融合得到最终2d特征n c。这部分保持和原始方法相同。
3. dataset送出的数据单元中，smpl vertex 和 smpl face 只需要一份了

检查我的要求是否逻辑合理，然后完成冗余性改造。 -->


<!-- 多视角训练的dataset中，计算询问点的depth时，使用的是光线追踪。为了计算询问点发出的8个视角的光线和smpl mesh的交点，居然将smpl根据视角旋转8次，然后询问点总是向-z方向射出光线来求交。我认为这种方式效率非常低，因为光线追踪计算量大，还要做num_view次。 更简单的处理办法实际上是提前制作num_view 个smpl depth map，然后询问点分别投影到投影到num_view个深度图上进行index，这样就也可以得到 v n 1 的depth_sample，你认为合理吗？ 要注意投影方式进行统一，depth map渲染必须用正交投影，询问点投影到depth
map 上也要使用正交投影。 如果你认为合理，并且可以减少dataset计算量，那么请你对相关代码进行改动。假设数据集中存在一个目录SMPLX_DEPTH，和RENDER目录内的数据组织方式一样，也就是有一个视角的rgb人物图片，就有一个视角的smpl depth map。 -->


<!-- 现在我有一个人体多视角数据集（我不想根据官方实现来重新渲染数据集）。数据集格式如下
Thuman2.1_render_1129/
    image/
        {sub}_{vid}_0.png (RGB图片)
    mask/
        {sub}_{vid}.png 
    normal/
        {sub}_{vid}.png （local 法线图）
    smpl_depth/
        {sub}_{vid}.png (0-255范围，使用时需要先归一化成0-1，再求倒数，才是真值)
    ProjParams.pkl(集中存储相机参数的文件，内部为一个字典，key为{sub}_{vid}，值为包含K、R、t的字典
                    。使用方式如下：      
                    K = params[key]["K"][0]
                    R = params[key]["R"][0]
                    t = params[key]["t"][0])
    test.txt(内为eval使用的sub条目)
    train.txt 
smpl/
    {sub}/
        mesh_smplx.obj
mesh/
    {sub}/
        {sub}.obj 

该数据集所有的mesh都是在-1到1空间内，相机参数和mesh、图片都是匹配的。图片都是2k分辨率。相机参数是透视投影的。 具体数据集在 /home/leinyun/dataset/下，你可以自行去学习具体数据格式。

现在我需要你为multi-view的训练写一个新的dataset，适配这个数据集。保证新dataset和net、训练、推理代码都是匹配的,可以在训练的代码中加入一个对使用旧、新数据集的判断。新dataset命名为TrainDataset_1129.py,位置在multi-view/lib/data/下。 新dataset的输出内容必须和旧dataset完全相同，以保证提供相同的接口。 -->



<!-- multi-view/apps/train_shape.py中，更改参数只能对opt的属性进行赋值，也就是必须写在py代码里。帮我实现从config文件中载入参数，config文件存放在mutli-view/configs/下。 config文件中包括如下常用参数： dataroot,loadSize,num_views,sigma, -->


