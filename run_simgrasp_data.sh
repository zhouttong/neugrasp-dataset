#!/bin/bash
export PYTHONPATH=$PYTHONPATH:.

GPUID=0

BLENDER_BIN=/home/zhou/blender-2.93.3-linux-x64/blender
#BLENDER_BIN=/mnt/disk/ZhouTong/blender/blender-2.93.3-linux-x64/blender

RENDERER_ASSET_DIR="./data/assets/"
BLENDER_PROJ_PATH="./data/assets/material_lib_graspnet-v2.blend"
#RENDERER_ASSET_DIR="/mnt/disk/ZhouTong/NeuGrasp-main/data/assets/"
#BLENDER_PROJ_PATH="/mnt/disk/ZhouTong/NeuGrasp-main/data/assets/material_lib_graspnet-v2.blend"

#scene="pile"  # [pile, packed, single]
#object_set="pile_subdiv"
scene="packed"  # [pile, packed, single]
object_set="packed_subdiv"

material_type="specular_and_transparent" # [specular_and_transparent, diffuse, mixed]
#render_frame_list="16,17,18,19"  #
render_frame_list="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23"  #
expname="datagenerate"
SIM_LOG_DIR="./dataset/${scene}/`date '+%Y%m%d-%H%M%S'`"

GUI=0
RVIZ=0
CHOOSE="best"  # [best, random, highest]
NUM_TRIALS=500
METHOD='datagenerate'  # [neugrasp]

mycount=0
while (( $mycount < $NUM_TRIALS )); do
   $BLENDER_BIN $BLENDER_PROJ_PATH --background --python scripts/sim_grasp_data.py \
   -- $mycount $GPUID $expname $scene $object_set $material_type \
   $RENDERER_ASSET_DIR $SIM_LOG_DIR $render_frame_list $METHOD $GUI $RVIZ $CHOOSE

((mycount=$mycount+1));
done;
