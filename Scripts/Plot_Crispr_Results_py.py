#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import pingouin as pg
import scipy.stats as stats
import statsmodels.api as sm
from scipy.stats import zscore
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from matplotlib.lines import Line2D
import matplotlib.lines as mlines
import math
from upsetplot import plot
import seaborn as sns


# In[3]:


##read crispr knock down behavior data##
wdir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/doc/submission_2025/Supplementary_tables/'
df_output = pd.read_excel(wdir+'Table S15 Dark avoidance changes in knockdown larvae.xlsx', sheet_name="behavior data", index_col=0)


# In[5]:


def outliers(x):
        Q1 = x.quantile(0.25)
        Q3 = x.quantile(0.75)
        IQR = Q3 - Q1
        limit1 = Q1 - 1.5*IQR
        limit2 = Q3 + 1.5*IQR
        return x[(x>limit1)&(x<limit2)]

df_all_norm_list = []
for i in range(len(list(df_output.groupby(['treatment','Pedigree'])))):
    treatment = list(df_output.groupby(['treatment','Pedigree']))[i][0][0]
    pedigree = list(df_output.groupby(['treatment','Pedigree']))[i][0][1]
    df = list(df_output.groupby(['treatment','Pedigree']))[i][1]
    df_norm_list = []
    for trait in df_output.columns[:-3]:
        df_norm_list.append(outliers(df[trait]))
    df_norm = pd.concat(df_norm_list,axis=1)
    df_norm['treatment'] = treatment
    df_norm['Pedigree'] = pedigree
    df_all_norm_list.append(df_norm)
df_mean_stats = pd.concat(df_all_norm_list)
df_mean_stats['week'] = df_mean_stats.index.str.split('-').str[0]

##find difference between nc and sr
diff_nc_sr = df_mean_stats.loc[(df_mean_stats.week=='20241030')&(df_mean_stats.treatment.isin(['nc','sr']))].groupby('treatment').mean(df_mean_stats.columns[:-3].to_list()).diff()

##adjust the sr for gene ksr2 since the control of ksr2 was nc not sr
df_mean_stats.loc[(df_mean_stats.week=='20230317')&(df_mean_stats.treatment=='sr'), df_mean_stats.columns[:-3].to_list()] = df_mean_stats.loc[(df_mean_stats.week=='20230317')&(df_mean_stats.treatment=='sr'), df_mean_stats.columns[:-3].to_list()].astype('float32')+diff_nc_sr.loc['sr',:].astype('float32')


# In[7]:


##perform statistical test##

def stats_test(df):
    def symbolize(x):
        if x>0.05:
            return 'ns'
        elif x>0.01:
            return '*'
        elif x>0.001:
            return '**'
        elif x>0.0001:
            return '*'*3

        else:
            return '*'*5
    
    com_res = []
    for j, param in enumerate(df.columns[:-2]):
        #performe two-way anova if there are multiple families
        if len(df.Pedigree.unique())>1:
            results = pg.anova(data=df, dv=param, between=['treatment','Pedigree']).round(3)
        #performe one-way anova if there is only one family
        else:
            results = pg.anova(data=df, dv=param, between='treatment').round(3)
        results['parameter'] = param
        results = results.loc[results['Source']=='treatment']
        results['mean_diff'] = df.loc[df['treatment'].str.contains('1_')][param].mean()-df.loc[df['treatment']=='2_sr'][param].mean()
        com_res.append(results)
    df_com_res = pd.concat(com_res)
    df_com_res['pval_adjust'] = pg.multicomp(df_com_res['p_unc'], method = 'fdr_bh', )[1]
    df_com_res['significance'] = df_com_res['pval_adjust'].apply(symbolize)
    
    return df_com_res.set_index('parameter')

dic_stats_test = {}
for week in df_mean_stats['week'].unique():
    df_input = df_mean_stats.loc[df_mean_stats['week']==week]
    for treatment in df_input['treatment'].unique():
        if treatment !='sr' and treatment !='nc':
            pedigrees = list(df_input.loc[df_input['treatment']==treatment].Pedigree.unique())
            df_comp = df_input.loc[(df_input['Pedigree'].isin(pedigrees)) &(df_input['treatment'].isin([treatment, 'sr']))].iloc[:,:-1]
            sample_size = df_comp['treatment'].value_counts()[treatment]
            df_comp['treatment'] = df_comp['treatment'].apply(lambda x: '1_'+x if x == treatment else '2_'+x)
            res = stats_test(df_comp)
            res['treatment']=treatment
            res['sample_size'] = sample_size
            key = treatment+'-'+week
            dic_stats_test.update({key:res})


# In[9]:


##re-organize statistical tests
res_list=[]
treatment_list = list(dic_stats_test.keys())
res_diff_list= []
sample_size_list = []
for treatment in dic_stats_test.keys():
    res_list.append(dic_stats_test[treatment]['pval_adjust'])
    res_diff_list.append(dic_stats_test[treatment]['mean_diff'])
    sample_size_list.append(dic_stats_test[treatment].iloc[0,-1])

##for genes tested in multiple experiments, select the experiment with largest sample size    
df_sample_size = pd.DataFrame({'sample_size':sample_size_list, 'gene':[x.split('-')[0] for x in list(dic_stats_test.keys())]})
df_sample_size.index = list(dic_stats_test.keys())
df_sample_size = df_sample_size.loc[df_sample_size['sample_size']>=12]
selected_treatment = df_sample_size.sort_values(by=['gene', 'sample_size'], ascending=False).drop_duplicates(subset=['gene']).index


df_res = pd.concat(res_list, axis=1)+0.0001
df_res.columns=treatment_list
df_res = df_res[selected_treatment]
df_res_diff = pd.concat(res_diff_list, axis=1)
df_res_diff.columns=treatment_list
df_res_diff = df_res_diff[selected_treatment]
df_res_diff.loc[df_res_diff.index.str.contains('LFDE')] = df_res_diff.loc[df_res_diff.index.str.contains('LFDE')]*(-1)
df_res = df_res.map(lambda x: 0.05 if x>0.05 else x)
df_res = df_res.mul(df_res_diff.map(lambda x: 1 if x>0 else -1))
df_plot = df_res.transpose()
orders = (abs(df_plot)<0.05).sum(axis=1).sort_values(ascending=False).index
df_plot = df_plot.loc[orders]
#df_plot = df_plot.loc[(abs(df_plot)==0.05).sum(axis=1)<df_plot.shape[1]]
npp_genes = ['sst7', 'npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3','vip','adcy']
df_plot = df_plot.loc[~df_plot.index.str.split('-').str[0].isin(npp_genes)]
df_plot_nonloco = df_plot.loc[:,~((df_plot.columns.str.contains('Velocity'))|(df_plot.columns.str[-2:]=='TD'))]
#df_plot_nonloco = df_plot_nonloco.loc[(abs(df_plot_nonloco)==0.05).sum(axis=1)<df_plot_nonloco.shape[1]]

#reorder genes based on phenotype changes
df_order = df_plot_nonloco.map(lambda x: 0 if abs(x)<0.05 else 1)
ordered_genes = df_order.sort_values(by=df_order.columns.to_list()).index
df_plot_nonloco = df_plot_nonloco.loc[ordered_genes]

#plot the heatmap of phenotypic changes for non-locomotor parameters
plt.rcdefaults()
f, ax = plt.subplots(2,2,figsize=(13,10),width_ratios=[2.5, 1], height_ratios=[3, 1],sharex=False)
plt.subplots_adjust(wspace=0.02, hspace=0.02)


temp1 = list(sns.cubehelix_palette(start=1.4, rot=0, hue=2,light=0.8, as_cmap=True, n_colors=50, reverse=True).colors)[30:]
temp2 = list(sns.cubehelix_palette(start=-0.4, rot=0,  hue=2, light=0.65,as_cmap=True,n_colors=50).colors)[30:]
colormap = temp1+temp2


g = sns.heatmap(df_plot_nonloco,cmap=sns.color_palette(palette=colormap, as_cmap=True),vmin = -0.049, vmax=0.049,linewidths=0, 
                cbar=False, mask=abs(df_plot_nonloco)==0.05,center = 0,linecolor='black',ax=ax[0][0])
g.set_yticklabels(df_plot_nonloco.index.str.split('-').str[0],fontsize=15, rotation=0)
g.set_xticklabels("")
g.set_xlabel("")
g.set_facecolor('black')
for _, spine in g.spines.items(): 
    spine.set_visible(True) 
    spine.set_linewidth(1)

#plot the heatmap of phenotypic changes for locomotor parameters
df_plot_loco = df_plot.loc[:,(df_plot.columns.str.contains('Velocity'))| (df_plot.columns.str[-2:]=='TD')]
df_plot_loco = df_plot_loco.loc[ordered_genes]
g = sns.heatmap(df_plot_loco,cmap=sns.color_palette(colormap, as_cmap=True),vmin = -0.049, vmax=0.049, linewidths=0, 
                cbar=False, mask=abs(df_plot_loco)==0.05,center = 0,linecolor='black',ax=ax[0][1])
g.set_yticklabels("")
g.set_xticklabels("")
sns.set_style("white")
g.set_facecolor("black")
g.set_xlabel("")
for _, spine in g.spines.items(): 
    spine.set_visible(True) 
    spine.set_linewidth(1)

##re-organize statistical tests
res_list=[]
treatment_list = list(dic_stats_test.keys())
res_diff_list= []
sample_size_list = []
for treatment in dic_stats_test.keys():
    res_list.append(dic_stats_test[treatment]['pval_adjust'])
    res_diff_list.append(dic_stats_test[treatment]['mean_diff'])
    sample_size_list.append(dic_stats_test[treatment].iloc[0,-1])

##for genes tested in multiple experiments, select the experiment with largest sample size    
df_sample_size = pd.DataFrame({'sample_size':sample_size_list, 'gene':[x.split('-')[0] for x in list(dic_stats_test.keys())]})
df_sample_size.index = list(dic_stats_test.keys())
df_sample_size = df_sample_size.loc[df_sample_size['sample_size']>=12]
selected_treatment = df_sample_size.sort_values(by=['gene', 'sample_size'], ascending=False).drop_duplicates(subset=['gene']).index

##change p-value for plot 
df_res = pd.concat(res_list, axis=1)+0.0001
df_res.columns=treatment_list
df_res = df_res[selected_treatment]
df_res_diff = pd.concat(res_diff_list, axis=1)
df_res_diff.columns=treatment_list
df_res_diff = df_res_diff[selected_treatment]
df_res_diff.loc[df_res_diff.index.str.contains('LFDE')] = df_res_diff.loc[df_res_diff.index.str.contains('LFDE')]*(-1)
df_res = df_res.map(lambda x: 0.05 if x>0.05 else x)
df_res = df_res.mul(df_res_diff.map(lambda x: 1 if x>0 else -1))
df_plot = df_res.transpose()
orders = (abs(df_plot)<0.05).sum(axis=1).sort_values(ascending=False).index
df_plot = df_plot.loc[orders]
#df_plot = df_plot.loc[(abs(df_plot)==0.05).sum(axis=1)<df_plot.shape[1]]
npp_genes = ['sst7', 'npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3','vip','adcy']
df_plot = df_plot.loc[df_plot.index.str.split('-').str[0].isin(npp_genes)]

##combine crhb related data
selected_list = []
for param in df_plot.loc[df_plot.index.str.contains('crhb')].columns:
    selected = (df_plot.loc[df_plot.index.str.contains('crhb')][param].abs()-0).sort_values().index[0]
    selected = df_plot.loc[df_plot.index.str.contains('crhb')].loc[selected,param]
    selected_list.append(selected)
df_plot = df_plot.loc[~df_plot.index.str.contains('crhb')]
df_plot.loc['crhb',:] = selected_list
df_plot_nonloco = df_plot.loc[:,~((df_plot.columns.str.contains('Velocity'))|(df_plot.columns.str[-2:]=='TD'))]

df_order = df_plot_nonloco.map(lambda x: 0 if abs(x)<0.05 else 1)
ordered_genes = df_order.sort_values(by=df_order.columns.to_list()).index
df_plot_nonloco = df_plot_nonloco.loc[ordered_genes]

#f, ax = plt.subplots(1,2,figsize=(20,5),width_ratios=[2, 1])
plt.subplots_adjust(wspace=0.05)

g = sns.heatmap(df_plot_nonloco,cmap=sns.color_palette(palette=colormap, as_cmap=True),vmin = -0.049, vmax=0.049,linewidths=0, 
                cbar=False, mask=abs(df_plot_nonloco)==0.05,center = 0,linecolor='black',ax=ax[1][0])
g.set_yticklabels(df_plot_nonloco.index.str.split('-').str[0],fontsize=15, rotation=0)
g.set_xticklabels(g.get_xticklabels(),fontsize=15, rotation=90)
g.set_xlabel("")
#sns.set_style("dark")
g.set_facecolor('black')
for _, spine in g.spines.items(): 
    spine.set_visible(True) 
    spine.set_linewidth(1)
    
df_plot_loco = df_plot.loc[:,(df_plot.columns.str.contains('Velocity'))| (df_plot.columns.str[-2:]=='TD')]
df_plot_loco = df_plot_loco.loc[ordered_genes]
g = sns.heatmap(df_plot_loco,cmap=sns.color_palette(colormap, as_cmap=True),vmin = -0.049, vmax=0.049, linewidths=0, 
                cbar=False, mask=abs(df_plot_loco)==0.05,center = 0,linecolor='black',ax=ax[1][1])
g.set_yticklabels("")
g.set_xticklabels(g.get_xticklabels(),fontsize=15, rotation=90)
sns.set_style("white")
g.set_facecolor('black')
g.set_xlabel("")
for _, spine in g.spines.items(): 
    spine.set_visible(True) 
    spine.set_linewidth(1)

plt.show()


# In[13]:


##re-organize statistical tests
res_list=[]
treatment_list = list(dic_stats_test.keys())
res_diff_list= []
sample_size_list = []
for treatment in dic_stats_test.keys():
    res_list.append(dic_stats_test[treatment]['pval_adjust'])
    res_diff_list.append(dic_stats_test[treatment]['mean_diff'])
    sample_size_list.append(dic_stats_test[treatment].iloc[0,-1])

##for genes tested in multiple experiments, select the experiment with largest sample size    
df_sample_size = pd.DataFrame({'sample_size':sample_size_list, 'gene':[x.split('-')[0] for x in list(dic_stats_test.keys())]})
df_sample_size.index = list(dic_stats_test.keys())
df_sample_size = df_sample_size.loc[df_sample_size['sample_size']>=12]
selected_treatment = df_sample_size.sort_values(by=['gene', 'sample_size'], ascending=False).drop_duplicates(subset=['gene']).index



df_res = pd.concat(res_list, axis=1)+0.0001
df_res.columns=treatment_list
df_res = df_res[selected_treatment]
df_res_diff = pd.concat(res_diff_list, axis=1)
df_res_diff.columns=treatment_list
df_res_diff = df_res_diff[selected_treatment]
df_res_diff.loc[df_res_diff.index.str.contains('LFDE')] = df_res_diff.loc[df_res_diff.index.str.contains('LFDE')]*(-1)
df_res = df_res.map(lambda x: 0.05 if x>0.05 else x)
df_res = df_res.mul(df_res_diff.map(lambda x: 1 if x>0 else -1))
df_plot = df_res.transpose()
orders = (abs(df_plot)<0.05).sum(axis=1).sort_values(ascending=False).index
df_plot = df_plot.loc[orders]
df_plot = df_plot.loc[(abs(df_plot)==0.05).sum(axis=1)<df_plot.shape[1]]

custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                 "xtick.labelsize":20,"ytick.labelsize":20,}
sns.set_theme(style="ticks", rc=custom_params)
f, ax = plt.subplots(1,1)


g = sns.histplot(data=(df_plot.abs()<0.05).sum(axis=1), bins=6, color='grey')
g.set_ylabel("")
g.set_ylim(0,8)
ax.grid(False)


# In[19]:


wdir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Crispr/data/Behavior_test/EthoVisionRaw/'
df_survival = pd.read_excel(wdir+'metadata.xlsx',index_col=None,sheet_name = "survival")
df_survival['Date'] =df_survival['Date'].astype('str')
df_survival.index = df_survival['Date']+'_'+df_survival['pedigree']
df_survival = df_survival.loc[~((df_survival.Date=='20250123')&(df_survival.treatment=='fam120a'))]

dic_res = {}
for index in df_survival.index.unique():
    sr_sr = df_survival.loc[df_survival['treatment']=='sr'].loc[index, 'survival_rate']
    for treatment in df_survival.loc[index, 'treatment'].unique():
        temp_sr = df_survival.loc[df_survival['treatment']==treatment].loc[index, 'survival_rate']
        temp_sr = round(temp_sr/sr_sr,3)
        if treatment in list(dic_res.keys()):
            dic_res[treatment].append(temp_sr)
        else:
            dic_res.update({treatment:[temp_sr]})
for treatment in list(dic_res.keys()):
    average = round(sum(dic_res[treatment])/len(dic_res[treatment]),3)
    dic_res[treatment] = average

##find lethal genes that has a survival rate less than 15% of the sr injected siblings
df_sr = pd.Series(dic_res)
lethal_genes = df_sr.loc[df_sr<0.2].index.to_list()
effect_genes = df_plot.index.str.split('-').str[0].to_list()
npp_genes = ['adcyap1b','sst7', 'npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3', 'pnocb']
temp_gene_list1 = set(effect_genes+npp_genes+lethal_genes)
no_effect_genes = set(list(dic_res.keys())).difference(temp_gene_list1)-set(['nc', 'sr'])


# In[21]:


##pie chart for gwas genes of cirspr validation
df_plot = df_res.transpose()
orders = (abs(df_plot)<0.05).sum(axis=1).sort_values(ascending=False).index
df_plot = df_plot.loc[orders]
df_plot = df_plot.loc[(abs(df_plot)==0.05).sum(axis=1)<df_plot.shape[1]]
npp_genes = ['sst7', 'npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3','adcy']
df_plot = df_plot.loc[~df_plot.index.str.split('-').str[0].isin(npp_genes+['pnocb'])]
df_plot_nonloco = df_plot.loc[:,~((df_plot.columns.str.contains('Velocity'))|(df_plot.columns.str[-2:]=='TD'))]
df_plot_nonloco = df_plot_nonloco.loc[(abs(df_plot_nonloco)==0.05).sum(axis=1)<df_plot_nonloco.shape[1]]
df_order = df_plot_nonloco.map(lambda x: 0 if abs(x)<0.05 else 1)
ordered_genes = df_order.sort_values(by=df_order.columns.to_list()).index
df_plot_nonloco = df_plot_nonloco.loc[ordered_genes]
gwas_genes_ko_validated = set(df_plot_nonloco.index.str.split('-').str[0])
gwas_genes_lethal = set(lethal_genes).difference(set(npp_genes+['pnocb']))
gwas_genes_no_effect = set(df_res.columns.str.split('-').str[0]).difference(gwas_genes_ko_validated).difference(set(npp_genes))

data = [len(gwas_genes_ko_validated), len(gwas_genes_lethal),len(gwas_genes_no_effect)] # Sample data

sns.set_style("whitegrid") # Set style for chart
plt.figure(figsize=(6,6)) # Set figure size
plt.pie(data) # Create pie chart
plt.show() # Show chart


# In[23]:


##pie chart for gwas genes of cirspr validation
data = [7, 0, 3] # Sample data
sns.set_style("whitegrid") # Set style for chart
plt.figure(figsize=(6,6)) # Set figure size
plt.pie(data, labels=None) # Create pie chart
plt.show() # Show chart


# In[25]:


df_genes_in_block = pd.read_pickle('/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/zebrafish2human/processed_data/GWAS_candidate_genes_20260113.pkl')
df_temp = df_genes_in_block.loc[df_genes_in_block.Mapped_genes.isin(df_plot_nonloco.index.str.split('-').str[0]),['Mapped_genes','chr','pos',3,4,6, 'QTL_no']]
df_temp['distance'] = df_temp.apply(lambda x: x[3]-x['pos'] if x[6]=='+' else x['pos']-x[4], axis=1)

from scipy.stats import combine_pvalues
df_com_p = df_plot_nonloco.apply(lambda x: combine_pvalues(abs(x))[1],axis=1).reset_index()
df_com_p['Mapped_genes'] = df_com_p['index'].str.split('-').str[0]
df_com_p = df_com_p.iloc[:, 1:]
df_plot = pd.merge(df_temp, df_com_p, on = 'Mapped_genes')
df_plot['cat'] = 'y'

df_plot1 = df_genes_in_block.loc[df_genes_in_block.Mapped_genes.isin(gwas_genes_no_effect),['Mapped_genes','chr','pos',3,4,6, 'QTL_no']]
df_plot1['distance'] = df_plot1.apply(lambda x: x[3]-x['pos'] if x[6]=='+' else x['pos']-x[4], axis=1)
df_plot1['cat'] = 'n'

df_plot2 = df_genes_in_block.loc[df_genes_in_block.Mapped_genes.isin(gwas_genes_lethal),['Mapped_genes','chr','pos',3,4,6, 'QTL_no']]
df_plot2['distance'] = df_plot2.apply(lambda x: x[3]-x['pos'] if x[6]=='+' else x['pos']-x[4], axis=1)
df_plot2['cat'] = 'l'

df_plot = pd.concat([df_plot,df_plot1, df_plot2])
df_plot = df_plot.fillna(0.05)
df_plot = df_plot.drop_duplicates()
df_plot = df_plot.sort_values('QTL_no')
df_plot['size'] = df_plot[0].apply(lambda x: (-1)*math.log(x, 10))
df_plot.loc[df_plot['cat']=='n','size'] = df_plot.loc[df_plot['cat']=='n','size']*20
df_plot.loc[df_plot['cat']=='l','size'] = df_plot.loc[df_plot['cat']=='l','size']*20

df_plot['xpos'] = df_plot['QTL_no'].rank(method='dense')

f, ax= plt.subplots(1,1, figsize=(7,4))
g = sns.scatterplot(data=df_plot, x="xpos", y="distance",size='size', style='cat', hue='cat', ax=ax, legend=False)
g.set_ylim(-3.5*1e6, 3.5*1e6)
g.set_xticks(np.arange(1,len(df_plot['QTL_no'].unique())+1))
g.set_xticklabels(df_plot['QTL_no'].unique(), fontsize = 15)
g.set_yticklabels(g.get_yticklabels(), fontsize = 15)
g.set_ylabel('')
g.set_xlabel('')
#g.grid(False)
plt.show()


# In[37]:


ice_summary = pd.read_excel("/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Crispr/data/Sanger_seq/large_scale_ko/ice_summary_v4.xlsx")
ice_summary['gene'] = ice_summary['Label'].str.split("_").str[0]
ice_summary = ice_summary.dropna(subset=['KO-Score'])

def agg_p(pval_list):
    final_p = 1
    for pval in pval_list:
        final_p = final_p*(1-pval)
    return (1-final_p)

pvals_fs_list = []
pvals_ko_list = []
for gene in ice_summary.gene.unique():
    pvals_fs = ice_summary.loc[ice_summary['gene']==gene].drop_duplicates('Label')['ICE']*0.01
    pvals_fs = agg_p(list(pvals_fs))
    pvals_fs_list.append(pvals_fs)
    pvals_ko = ice_summary.loc[ice_summary['gene']==gene].drop_duplicates('Label')['KO-Score']*0.01
    pvals_ko = agg_p(list(pvals_ko))
    pvals_ko_list.append(pvals_ko)

df_res = pd.DataFrame({"frame_shift":pvals_fs_list, "KO":pvals_ko_list})
df_res.index = ice_summary.gene.unique()
df_res = df_res.sort_values('KO', ascending=False)
df_res = df_res.reset_index()
df_res.rename(columns={'index':'gene'}, inplace=True)
df_res= df_res.dropna()

df_res = pd.DataFrame({"frame_shift":pvals_fs_list, "KO":pvals_ko_list})
df_res.index = ice_summary.gene.unique()
df_res = df_res.sort_values('KO', ascending=False)
df_res = df_res.reset_index()
df_res.rename(columns={'index':'gene'}, inplace=True)
df_res= df_res.dropna()

f, ax = plt.subplots(1,1, figsize=(8,6))
custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                 "xtick.labelsize":20,"ytick.labelsize":20,}
sns.set_theme(style="ticks", rc=custom_params)
g = sns.histplot(data=df_res.KO, bins=8, color='grey', ax=ax)
g.set_ylabel("")
g.set_xlabel("")
g.set_ylim(0,8)
g.set_yticks(np.arange(0,10,2))
g.set_yticklabels(np.arange(0,10,2),fontsize=20)
ax.grid(False)


# In[33]:


f,ax= plt.subplots(1,2, figsize=(30,9),width_ratios=(7.5,2.5),sharey=True)
plt.subplots_adjust(wspace=0.05)
npp_genes = ['sst7', 'npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3']

custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                 "xtick.labelsize":20,"ytick.labelsize":20,}
sns.set_theme(style="ticks", rc=custom_params)

df_plot = df_res.loc[~df_res.gene.isin(npp_genes+['ttyh3b'])]
ax[0].bar(df_plot.gene, df_plot['frame_shift'], color='#EAD6B8', alpha=1, label='Value1')
ax[0].bar(df_plot.gene, df_plot['KO'], color='#AA6926', alpha=1, label='Value1')
ax[0].tick_params(axis='x', rotation=45)
ax[0].set_yticks(np.arange(0,1.5,0.5))
ax[0].set_yticklabels(np.arange(0,1.5,0.5))
ax[0].set_xlim(left=-0.5)

##plot NPGs
npp_genes = ['sst7', 'npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3','adcyap1b']
df_plot = df_res.loc[df_res.gene.isin(npp_genes)]
ax[1].bar(df_plot.gene, df_plot['frame_shift'], color='#EAD6B8', alpha=1, label='Value1')
ax[1].bar(df_plot.gene, df_plot['KO'], color='#AA6926', alpha=1, label='Value1')
ax[1].tick_params(axis='x', rotation=45)
#ax.set_xticklabels(ax.get_xticklabels(), size=12)
ax[1].set_xlim(left=-0.5)

plt.show()


# In[35]:


f,ax= plt.subplots(1,2, figsize=(40,9),width_ratios=(7,1.5),sharey=True)
plt.subplots_adjust(wspace=0.05)
npp_genes = ['sst7', 'npy', 'adcyap1b','penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3']

custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                 "xtick.labelsize":20,"ytick.labelsize":25,}
sns.set_theme(style="ticks", rc=custom_params)

df_sr.loc[~df_sr.index.isin(npp_genes+['nc', 'sr', 'crhb1', 'crhb2', 'crhb3', 'pnocb'])].sort_values(ascending=False).plot.bar(color='grey', ax=ax[0])
ax[0].set_ylim(0,1.01)
ax[0].tick_params(axis='x', rotation=45)
ax[0].set_yticks(np.arange(0,1.01,0.2))
ax[0].set_yticklabels(np.around(np.arange(0,1.01,0.2), decimals=1))
#ax[0].set_xlim(left=-0.5)


df_sr.loc[['sst7', 'adcyap1b','npy', 'penkb', 'vgf', 'pyya', 'pyyb','ccka','vip','crhb', 'crhb1', 'crhb2', 'crhb3']].iloc[:-3].sort_values(ascending=False).plot.bar(color='grey', ax=ax[1])
ax[1].tick_params(axis='x', rotation=45)
#ax[1].set_xlim(left=-0.5)

plt.show()


# In[ ]:




