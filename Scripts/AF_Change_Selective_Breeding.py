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
import statsmodels.formula.api as smf
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from matplotlib.lines import Line2D
import matplotlib.lines as mlines
import math
import seaborn as sns
import pickle


# ### Part 1. Select control SNPs for each peak SNP

# In[617]:


df_ld_block =pd.read_pickle('/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Gwas/data/LD_block/20250525/ld_block_info_20250903.pkl')


# In[1318]:


peak_snp = "23:4911792"
wdir = "/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Allele_Freq_Change_Selective_Breeding/results/"
df_af = pd.read_csv(wdir+peak_snp.replace(":", "_")+'_alleles_AF_GWAS.tsv', sep = '\t')
df_af.index= df_af['SNP']
df_af


# In[1320]:


df_temp = df_ld_block.loc[df_ld_block.Peak_SNP==peak_snp ]['SNPs_nearby'].iloc[0]
block_start = df_ld_block.loc[df_ld_block['Peak_SNP']==peak_snp,'block_start'].iloc[0]
block_end = df_ld_block.loc[df_ld_block['Peak_SNP']==peak_snp,'block_end'].iloc[0]
df_temp = df_temp.loc[(df_temp['pos']>=block_start)&(df_temp['pos']<=block_end)]
df_temp


# In[1322]:


cols = ['A1', 'A2', 'Freq', 'b', 'se', 'p']
mask = df_af['A1'].isna()
df_af.loc[mask, cols] = df_temp.loc[df_af.index[mask], cols]

##identify VDA allele
##if the trait is LFDE, A1 with negative b is the VDA allele
##otherwise, A1 with positive b is the VDA allele
if (
    df_ld_block.loc[df_ld_block["Peak_SNP"] == peak_snp, "trait"]
    .astype(str)
    .str.contains("LFDE", na=False)
    .any()
):
    df_af['VDA_allele'] = df_af[['b', 'A1', 'A2']].apply(lambda x: x['A1'] if x['b']<0 else x['A2'],axis=1)
else:
    df_af['VDA_allele'] = df_af[['b', 'A1', 'A2']].apply(lambda x: x['A1'] if x['b']>0 else x['A2'],axis=1)
    
df_af['VAF_G'] = df_af.apply(lambda x: x['Freq'] if x['VDA_allele']==x['A1'] else 1-x['Freq'], axis=1)
df_af['VAF_S'] = df_af.apply(lambda x: x['p1'] if x['VDA_allele']==x['ALT'] else 1-x['p1'], axis=1)
df_af['VAF_V'] = df_af.apply(lambda x: x['p2'] if x['VDA_allele']==x['ALT'] else 1-x['p2'], axis=1)

df_af['V-S_VAF'] = df_af['VAF_V']-df_af['VAF_S']
df_af['V-G_VAF'] = df_af['VAF_V']-df_af['VAF_G']
df_af['S-G_VAF'] = df_af['VAF_S']-df_af['VAF_G']


# In[1323]:


df_snp_info = pd.read_csv(wdir+peak_snp.replace(":", "_")+'.control_region_SNPs.tsv', sep='\t')
df_snp_info['pos'] = df_snp_info['SNP'].str.split(':').str[1].astype(int)
df_snp_info = df_snp_info.sort_values('pos')
df_snp_info


# In[1324]:


df_exclude_regions = df_ld_block.loc[df_ld_block.chr==int(peak_snp.split(":")[0])].drop_duplicates('Peak_SNP')[['block_start', 'block_end']]
def snp_pos_check(df_exclude_regions,pos):
    for i in range(0,df_exclude_regions.shape[0]):
        start_temp = df_exclude_regions.iloc[i,0]
        end_temp = df_exclude_regions.iloc[i,1]
        if pos>=start_temp and pos<=end_temp:
            return 'y'
        else:
            return 'n'
df_snp_info['exclude'] = df_snp_info['pos'].apply(lambda x: snp_pos_check(df_exclude_regions,x))
df_snp_info = df_snp_info.loc[df_snp_info['exclude']=='n']


# In[1325]:


exclude_anchor_list =[]
for anchor in df_snp_info['anchor_SNP'].unique():
    pos_temp = int(anchor.split(":")[1])
    if snp_pos_check(df_exclude_regions,pos_temp)=='y':
        exclude_anchor_list.append(anchor)
df_snp_info = df_snp_info.loc[~df_snp_info.anchor_SNP.isin(exclude_anchor_list)]


# In[1326]:


##find minimum r2 of the significant SNPs towards the peak SNP
r2_thresh= df_temp.loc[df_temp['-log10_P']>6.81,'r2'].min()
##if there is not other significant SNPs, use anchor SNPs as control SNPs
##else, use anchor SNPs together with its linked SNPs (r2>r2_thresh) as control SNPs
if r2_thresh==1:
   df_selected_control =  df_af.loc[df_af['SNP'].isin(df_snp_info['anchor_SNP'])]
else:
    df_selected_control = df_af.loc[df_af['SNP'].isin(df_snp_info.loc[df_snp_info['R2']>r2_thresh]['SNP'])]
df_selected_control.sort_values('V-S_VAF',ascending=False).head()


# In[1327]:


df_test_alleles = df_af.loc[df_af['SNP'].isin(df_temp.loc[df_temp['-log10_P']>6.81].index)]
df_test_alleles


# In[1330]:


g3_control = df_selected_control.loc[df_selected_control['V-S_VAF']>0.2].drop_duplicates('SNP').shape[0]
g1_control = df_selected_control.loc[df_selected_control['V-S_VAF']<-0.2].drop_duplicates('SNP').shape[0]
g2_control = df_selected_control.loc[(df_selected_control['V-S_VAF']<0.2)&(df_selected_control['V-S_VAF']>-0.2)].drop_duplicates('SNP').shape[0]

g3_test = df_test_alleles.loc[df_test_alleles['V-S_VAF']>0.2].drop_duplicates('SNP').shape[0]
g1_test = df_test_alleles.loc[df_test_alleles['V-S_VAF']<-0.2].drop_duplicates('SNP').shape[0]
g2_test = df_test_alleles.loc[(df_test_alleles['V-S_VAF']<0.2)&(df_test_alleles['V-S_VAF']>-0.2)].drop_duplicates('SNP').shape[0]


# In[1340]:


##save results for individual peak SNP or QTL 
df_selected_control.to_csv(wdir+peak_snp.replace(":", "_")+'_af_control_snps.csv')#result file with info of control SNPs
df_test_alleles.to_csv(wdir+peak_snp.replace(":", "_")+'_af_test_snps.csv')#result file with info of test SNPs


# ## Part 2. combine results from all QTLs ###

# In[1358]:


df_control = []
for file in os.listdir(wdir):
    if file.endswith('_af_control_snps.csv'):
        df_temp = pd.read_csv(wdir+file)
        df_temp['type'] = 'control'
        df_temp['peak_SNP'] = file.split('_af_control_snps.csv')[0]
        df_control.append(df_temp)
df_control = pd.concat(df_control)
df_control.head()


# In[1364]:


df_test = []
for file in os.listdir(wdir):
    if file.endswith('_af_test_snps.csv'):
        df_temp = pd.read_csv(wdir+file)
        df_temp['type'] = 'test'
        df_temp['peak_SNP'] = file.split('_af_test_snps.csv')[0]
        df_test.append(df_temp)
df_test = pd.concat(df_test)
df_test.head()


# In[1490]:


from scipy.stats import fisher_exact
control_pos = df_control.loc[df_control['V-S_VAF']>0.2].drop_duplicates('SNP').shape[0]
control_neg = df_control.loc[df_control['V-S_VAF']<-0.2].drop_duplicates('SNP').shape[0]
control_total = df_control.drop_duplicates('SNP').shape[0]
test_pos = df_test.loc[df_test['V-S_VAF']>0.2].drop_duplicates('SNP').shape[0]
test_neg = df_test.loc[df_test['V-S_VAF']<-0.2].drop_duplicates('SNP').shape[0]
test_total = df_test.drop_duplicates('SNP').shape[0]
# Example 2x2 table: [[a, b], [c, d]]
table = [[control_pos, control_neg],
         [test_pos, test_neg]]

odds_ratio, p_value = fisher_exact(table, alternative='two-sided')

print(f"Odds ratio: {odds_ratio:.7f}")
print(f"P-value: {p_value:.7f}")

# Example 2x2 table: [[a, b], [c, d]]
table = [[control_pos, control_total-control_pos],
         [test_pos, test_total-test_pos]]

odds_ratio, p_value = fisher_exact(table, alternative='two-sided')

print(f"Odds ratio: {odds_ratio:.7f}")
print(f"P-value: {p_value:.7f}")


# In[1454]:


f, ax = plt.subplots(1,1)
sns.kdeplot(data=df_control, x='V-S_VAF', fill=True, color='#4EA72E')
sns.kdeplot(data=df_test, x='V-S_VAF', fill=True, color='#FF0000')
ax.set_xticks(np.arange(-1,1.1,0.2))
ax.set_xlabel('')
ax.set_ylabel('')
ax.set_ylim(0,7)
sns.despine()
plt.show()


# In[1482]:


df_plot = pd.DataFrame({
    'Part A': [control_pos/(control_pos+control_neg), test_pos/(test_pos+test_neg)],
    'Part B': [control_neg/(control_pos+control_neg), test_neg/(test_pos+test_neg)]
}, index=['Bar1', 'Bar 2'])

# Plot stacked bars
f, ax = plt.subplots(1,1, figsize=(8,8))
df_plot.plot(
    kind='bar',
    stacked=True,
    color=['#87986A', '#78293D'], 
    width=0.5,
    edgecolor='none',
    legend=False,ax=ax
)

ax.containers[0][0].set_facecolor('#4F6D4A') 
ax.containers[1][0].set_facecolor('#9BB58E')

ax.containers[0][1].set_facecolor('#78293D')
ax.containers[1][1].set_facecolor('#C96A7B')

ax.set_xticklabels('')
ax.set_ylabel('')
ax.tick_params(axis='y', labelsize=20)
ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout()
plt.show()

