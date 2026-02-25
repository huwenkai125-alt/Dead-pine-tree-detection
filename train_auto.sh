#!/usr/bin/env bash

export CUDA_LAUNCH_BLOCKING=1
export unsup_start_iter=1600
export unsup_warmup_iter=800
CONFIG=configs/PseCo/PseCo_faster_rcnn_r50_caffe_fpn_coco_180k.py
PORT=29500

run_training() {
    work_dir=$1
    load_from=$2
    DIR=$3
    epoch=$4
    python -m torch.distributed.launch --nproc_per_node=1 --master_port=${PORT} \
        tools/train.py $CONFIG --work-dir $work_dir --launcher=pytorch --load-from $load_from \
        --cfg-options data.train.sup.ann_file=mydata/$DIR/annotations/train_sup.json \
                      data.train.sup.img_prefix=mydata/$DIR/images/train_sup \
                      data.train.unsup.img_prefix=mydata/$DIR/images/train_unsup \
                      data.train.unsup.ann_file=mydata/$DIR/annotations/train_unsup.json \
                      data.val.ann_file=mydata/one_labeled/annotations/val.json \
                      data.val.img_prefix=mydata/one_labeled/images/val \
                      data.samples_per_gpu=16 \
                      data.sampler.train.epoch_length=388 \
                      runner.max_iters=$epoch \
                      semi_wrapper.train_cfg.save_file=$work_dir
            }

run_predict(){
  CHECKPOINT=$1
  DIR=$2
  PRECENT_DIR=$3
  ORIGIN_DIR=$4
  SIZE=$5
  LEN=$6
  RATIO=$7

  IMG_SUP=mydata/$ORIGIN_DIR/images/train_sup
  IMG_UNSUP=mydata/$ORIGIN_DIR/images/train_unsup
  NEW_IMG_SUP=mydata/$PRECENT_DIR/$DIR/images/train_sup
  NEW_IMG_UNSUP=mydata/$PRECENT_DIR/$DIR/images/train_unsup
  XML_UNSUP=mydata/$ORIGIN_DIR/labels/train_unsup
  XML_SUP=mydata/$ORIGIN_DIR/labels/train_sup
  NEW_XML_SUP=mydata/$PRECENT_DIR/$DIR/labels/train_sup
  NEW_XML_UNSUP=mydata/$PRECENT_DIR/$DIR/labels/train_unsup
  PICK_IMG=mydata/$PRECENT_DIR/$DIR/images/pick_img
  INDICATOR_DIR=mydata/$PRECENT_DIR/$DIR
  INDICATOR_JSON=mydata/$PRECENT_DIR/$DIR/$DIR.json
  JSON_PATH=active_img_checkpoints/one/iou.json
  MODE=e

python tools/predict_sample.py $CONFIG $CHECKPOINT --change_len $LEN --alpha 0.5 --iter 20000 --ratio $RATIO \
        --mode $MODE --tao_size $SIZE\
        --img_sup $IMG_SUP --img_unsup $IMG_UNSUP \
        --new_img_sup $NEW_IMG_SUP --new_img_unsup $NEW_IMG_UNSUP \
        --xml_unsup $XML_UNSUP --xml_sup $XML_SUP \
        --new_xml_sup $NEW_XML_SUP --new_xml_unsup $NEW_XML_UNSUP \
        --pick_img $PICK_IMG --indicator_json $INDICATOR_JSON\
        --json_path $JSON_PATH --indicator_dir $INDICATOR_DIR\
    --cfg-options data.test.ann_file=mydata/$ORIGIN_DIR/annotations/train_unsup.json \
                  data.test.img_prefix=mydata/$ORIGIN_DIR/images/train_unsup
}

run_voc2coco(){
  DIR=$1
  PRECENT=$2


  python tools/voc2coco.py mydata/$PRECENT/labels/$DIR \
          mydata/$PRECENT/annotations/$DIR.json \
          $DIR
}



run_predict "ablation/entropy-4_twenty2thirty/iter_12000.pth" "thirty2thirtyfive" "active/ablation/entropy-4" "active/ablation/entropy-4/twenty2thirty" 4 270 4
run_voc2coco "train_sup" "active/ablation/entropy-4/thirty2thirtyfive"
run_voc2coco "train_unsup" "active/ablation/entropy-4/thirty2thirtyfive"
run_training "ablation/entropy-4_thirty2thirtyfive" "ablation/entropy-4_twenty2thirty/iter_12000.pth" "active/ablation/entropy-4/thirty2thirtyfive" "8000"
run_training "ablation/entropy-4_one2ten2" "active_img_checkpoints/one/iter_20000.pth" "active/ablation/entropy-4/one2ten" "14000"

run_predict "ablation/entropy-4_one2ten/iter_4000.pth" "entropy->2.5" "active/sevenpoint2ten" "active/five2sevenpoint/entropy->2.5" 8 135 4



