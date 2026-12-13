import { SidebarManager } from '/loras_static/js/components/SidebarManager.js';

const loadPhysicalTree = SidebarManager.prototype.loadFolderTree;

SidebarManager.prototype.loadFolderTree = async function () {
    const page = this.pageType;
    try {
        const response = await fetch(`/api/lm/${page}/unified-folder-tree?storage_catalog=1`);
        if (!response.ok) throw new Error(`Folder catalog returned ${response.status}`);
        const { tree } = await response.json();
        if (!tree?.Local || !tree?.NAS) throw new Error('Storage catalog unavailable');
        this.storageCatalog = true;
        this.displayMode = 'tree';
        this.treeData = tree;
        this.nonEmptyFolders = null;
        this.emptyFolderCount = null;
        this.folderTreeLoaded = true;
        this.renderFolderDisplay();
        for (const id of ['sidebarCreateFolder', 'sidebarViewOptions']) {
            const button = document.getElementById(id);
            if (button) button.style.display = 'none';
        }
    } catch (error) {
        console.error('Could not load storage catalog', error);
        this.storageCatalog = false;
        await loadPhysicalTree.call(this);
    }
};

// Preserve the manager's native cards, selection, paging and filters.
const nativeFetch = window.fetch;
window.fetch = function (input, options) {
    if (typeof input === 'string') {
        const url = new URL(input, location.origin);
        const folder = url.searchParams.get('folder') ?? '';
        if (url.origin === location.origin && /^\/api\/lm\/(?:recipes(?:\/list)?|[^/]+\/list)$/.test(url.pathname)
            && /^(Local|NAS)(?:\/|$)/.test(folder)) {
            url.searchParams.set('storage_catalog', '1');
            return nativeFetch.call(this, url, options);
        }
    }
    return nativeFetch.call(this, input, options);
};

for (const name of ['handleTreeContextMenu', 'handleFolderDrop', 'handleFolderDragEnter', 'handleFolderDragOver']) {
    const native = SidebarManager.prototype[name];
    SidebarManager.prototype[name] = function (...args) {
        if (!this.storageCatalog) return native.apply(this, args);
    };
}
