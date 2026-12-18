"""Additional diagnostic only. Never use source membership for fitting or primary ranking."""
from assessment import *
def main():
    external=Path(os.environ['BEKER_LIST'])
    assert digest(external)==load('id_intersection')['public_sha256']
    pub=set(map(int,external.read_text().splitlines()))
    inlist=np.array([int(r['reaction_id']) in pub for r in rows])
    assert inlist.sum()==70
    groups=tasks['block_1'][3]
    res=[];shift=[];levels=[]
    for proto in dict.fromkeys(k[:-2] for k in tasks):
        idx,f,g,v=combine(proto)
        same=[];recipe_seen=[];scaffold=[];family=[];duo=[]
        for j in range(1,6):
            a,c,b,_,_=tasks[proto+'_'+str(j)]
            assert np.array_equal(b,idx[f==j])
            same.append(np.isin(groups[b],groups[a]))
            recipe_seen.append(np.isin(recipe[b],recipe[a]))
            scaffold.append(np.isin(scf[b],scf[a]))
            for history,unit in ((family,role0),(duo,role1)):
                tag=unit*5000+recipe
                history.append(np.isin(tag[b],tag[a]))
        same,recipe_seen,scaffold,family,duo=map(np.concatenate,[same,recipe_seen,scaffold,family,duo])
        assert np.array_equal(recipe_seen,~v['novel'])
        shift.append(dict(protocol=proto,n=len(idx),same_run=same.sum(),same_recipe=recipe_seen.sum(),same_scaffold=scaffold.sum(),
            either_substrate_recipe=(family|duo).sum(),neither_recipe_nor_scaffold=(~(scaffold|recipe_seen)).sum()))
        for tag,mask in [('shared_run',same),('new_run',~same),('new_recipe_and_scaffold',~(recipe_seen|scaffold)),
                         ('shared_recipe_not_run',recipe_seen&~same),('outside_public_list',~inlist[idx]),
                         ('shared_role_recipe',family|duo),('no_role_recipe',~(family|duo))]:
            if mask.sum()<30:continue
            for m in ['MAE','MSE','BY','RF','J','U']:
                if m in v:res.append(dict(protocol=proto,cohort=tag,model=m,**stats(y[idx][mask],v[m][mask])))
        for m in ('prob','AP','RF','MAE'):
            pick=select(v[m],idx,f,.1)
            for r,mask in [('novel',~recipe_seen),('shared',recipe_seen),('all',np.ones(len(idx),bool))]:
                take=pick&mask
                if take.sum()<10:continue
                t=y[idx];err=t-v['MAE']
                levels.append(dict(protocol=proto,ranker=m,region=r,matches=mask.sum(),k=take.sum(),high_hits=(t[take]>=80).sum(),
                      hit_rate=(t[take]>=80).mean(),mean_y=t[take].mean(),low_rate=(t[take]<=30).mean(),
                      below50=(t[take]<50).mean(),point_mae=abs(err[take]).mean()))
    write('exposure',shift);write('series_diagnostic',res);write('candidate_composition',levels)
if __name__=='__main__':main()
