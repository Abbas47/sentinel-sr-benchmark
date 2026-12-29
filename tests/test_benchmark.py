import numpy as np
import pytest
pytest.importorskip('scipy')
from sentinel_sr.experiment import block_consistent, binary_scores, correlation, mapping_features, read_remote_grid
from sentinel_sr.raster import average_blocks


def test_block_projection_preserves_means_and_zero_mean_detail():
    rng=np.random.default_rng(2026)
    lr=rng.uniform(.1,.8,(4,5,7)).astype('float32')
    sr=rng.uniform(.1,.8,(4,20,28)).astype('float32')
    out=block_consistent(lr,sr)
    np.testing.assert_allclose(average_blocks(out,4),lr,atol=2e-7)
    # A constant correction within a footprint leaves within-footprint contrasts unchanged.
    np.testing.assert_allclose(out[:,0,0]-out[:,1,1],sr[:,0,0]-sr[:,1,1],atol=2e-7)
    np.testing.assert_allclose(block_consistent(lr,out),out,atol=2e-7)


def test_tree_iou_and_f1_have_known_answers():
    truth=np.zeros((20,20),bool);truth[5:15,5:15]=True
    pred=truth.copy();pred[5:10,5:15]=False
    score=binary_scores(truth,pred,np.ones_like(truth))
    assert score['tree_iou']==pytest.approx(.5)
    assert score['tree_f1']==pytest.approx(2/3)
    assert score['confusion']==dict(tp=50,fp=0,fn=50,tn=300)


def test_boundary_metric_respects_tolerance_and_ignores_invalid_pixels():
    truth=np.zeros((40,40),bool);truth[10:30,10:30]=True
    pred=np.roll(truth,1,axis=1)
    valid=np.ones_like(truth)
    score=binary_scores(truth,pred,valid)
    assert score['boundary_f1']==pytest.approx(1)
    pred[0,:]=True
    valid[0,:]=False
    assert binary_scores(truth,pred,valid)['boundary_f1']==score['boundary_f1']


def test_reference_correlation_does_not_assume_equal_sensor_units():
    a=np.arange(100).reshape(10,10)
    assert correlation(a,a*255+500,np.ones_like(a,bool))==pytest.approx(1)
    assert correlation(a,np.ones_like(a),np.ones_like(a,bool)) is None


def test_mapping_features_use_the_correct_red_and_nir_bands():
    bgrn=np.zeros((4,3,3),dtype='float32')
    bgrn[2]=.2;bgrn[3]=.6
    features=mapping_features(bgrn)
    assert features.shape==(9,6)
    np.testing.assert_allclose(features[:,4],.5,atol=1e-6)
    np.testing.assert_allclose(features[:,5],.6)


def test_naip_nir_zero_is_not_transparency(tmp_path):
    import rasterio
    from affine import Affine
    from rasterio.enums import ColorInterp,Resampling
    path=tmp_path/'rgbnir-declared-alpha.tif'
    a=np.full((4,8,8),100,dtype='uint8');a[3]=0
    t=Affine(1,0,500000,0,-1,4800000)
    with rasterio.open(path,'w',driver='GTiff',width=8,height=8,count=4,
                       dtype='uint8',nodata=0,crs='EPSG:32618',transform=t) as dst:
        dst.write(a)
        dst.colorinterp=(ColorInterp.red,ColorInterp.green,ColorInterp.blue,ColorInterp.alpha)
    out=read_remote_grid(path,(4,4),t*Affine.scale(2),'EPSG:32618',Resampling.average,[1,2,3,4])
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:3],100)
    np.testing.assert_allclose(out[3],0)
