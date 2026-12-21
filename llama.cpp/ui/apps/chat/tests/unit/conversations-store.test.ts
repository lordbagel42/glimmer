// Field updates to the active conversation must keep the object identity
// stable: effects that track the identity ( the chat screen's sibling-info
// refresh ) refire on every identity change, which used to trigger a full
// message refetch on every send and tool result.

import { beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/services/database.service.ts', () => ({
	DatabaseService: {
		getConversation: vi.fn(),
		getConversationMessages: vi.fn(),
		updateConversation: vi.fn(),
		updateCurrentNode: vi.fn()
	}
}));

import { DatabaseService } from '#lib/services/database.service.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/database.js';

const getConversationMock = vi.mocked(DatabaseService.getConversation);
const getMessagesMock = vi.mocked(DatabaseService.getConversationMessages);
const updateCurrentNodeMock = vi.mocked(DatabaseService.updateCurrentNode);

function makeConversation(overrides: Partial<DatabaseConversation> = {}): DatabaseConversation {
	return {
		currNode: 'node-1',
		id: 'conv-1',
		lastModified: 1000,
		name: 'conversation',
		...overrides
	};
}

async function loadActive(conversation: DatabaseConversation, messages: DatabaseMessage[]) {
	getConversationMock.mockResolvedValue(conversation);
	getMessagesMock.mockResolvedValue(messages);

	expect(await conversationsStore.loadConversation(conversation.id)).toBe(true);
}

beforeEach(() => {
	getConversationMock.mockReset();
	getMessagesMock.mockReset();
	updateCurrentNodeMock.mockReset();
	updateCurrentNodeMock.mockResolvedValue(undefined);
	vi.mocked(DatabaseService.updateConversation).mockReset();
	vi.mocked(DatabaseService.updateConversation).mockResolvedValue(undefined);
});

describe('active conversation identity', () => {
	it('hands the load read off exactly once', async () => {
		await loadActive(makeConversation(), []);

		expect(conversationsStore.consumeLastLoadedMessages('conv-1')).toEqual([]);
		// a second consume is a miss: branch actions must fall back to a refetch
		expect(conversationsStore.consumeLastLoadedMessages('conv-1')).toBeNull();
	});

	it('writes currNode in place on updateCurrentNode', async () => {
		await loadActive(makeConversation(), []);
		const before = conversationsStore.activeConversation;

		await conversationsStore.updateCurrentNode('node-2');

		expect(conversationsStore.activeConversation).toBe(before);
		expect(conversationsStore.activeConversation?.currNode).toBe('node-2');
	});

	it('does not fail when the conversation closes during the updateCurrentNode write', async () => {
		await loadActive(makeConversation(), []);
		updateCurrentNodeMock.mockImplementation(async () => {
			conversationsStore.clearActiveConversation();
		});

		await expect(conversationsStore.updateCurrentNode('node-2')).resolves.toBeUndefined();

		expect(updateCurrentNodeMock).toHaveBeenCalledWith('conv-1', 'node-2');
		expect(conversationsStore.activeConversation).toBeNull();
	});

	it('leaves another conversation alone when it opens during the updateCurrentNode write', async () => {
		await loadActive(makeConversation(), []);
		updateCurrentNodeMock.mockImplementation(async () => {
			await loadActive(makeConversation({ currNode: 'other-node', id: 'conv-2' }), []);
		});

		await conversationsStore.updateCurrentNode('node-2');

		expect(updateCurrentNodeMock).toHaveBeenCalledWith('conv-1', 'node-2');
		expect(conversationsStore.activeConversation?.id).toBe('conv-2');
		expect(conversationsStore.activeConversation?.currNode).toBe('other-node');
	});

	it('writes renamed and pinned fields in place on applyConversationUpdate', async () => {
		await loadActive(makeConversation(), []);
		const before = conversationsStore.activeConversation;

		conversationsStore.applyConversationUpdate('conv-1', { name: 'renamed', pinned: true });

		expect(conversationsStore.activeConversation).toBe(before);
		expect(conversationsStore.activeConversation?.name).toBe('renamed');
		expect(conversationsStore.activeConversation?.pinned).toBe(true);
	});

	it('writes lastModified in place on updateConversationTimestamp', async () => {
		await loadActive(makeConversation(), []);
		const before = conversationsStore.activeConversation;

		conversationsStore.updateConversationTimestamp('conv-1');

		expect(conversationsStore.activeConversation).toBe(before);
		expect(conversationsStore.activeConversation?.lastModified).toBeGreaterThan(1000);
	});
});

describe('settleCurrentNode after a reply finishes', () => {
	it('leaves another open conversation on its own node', async () => {
		await loadActive(makeConversation({ currNode: 'b-leaf', id: 'conv-2' }), []);
		getConversationMock.mockResolvedValue(makeConversation({ currNode: 'a-reply', id: 'conv-1' }));

		await conversationsStore.settleCurrentNode('conv-1', 'a-reply');

		expect(conversationsStore.activeConversation?.currNode).toBe('b-leaf');
		expect(updateCurrentNodeMock).not.toHaveBeenCalled();
	});

	it('keeps a branch the user selected while the reply streamed', async () => {
		await loadActive(makeConversation({ currNode: 'sibling' }), []);
		getConversationMock.mockResolvedValue(makeConversation({ currNode: 'sibling' }));

		await conversationsStore.settleCurrentNode('conv-1', 'reply');

		expect(conversationsStore.activeConversation?.currNode).toBe('sibling');
		expect(updateCurrentNodeMock).not.toHaveBeenCalled();
	});

	it('shows the finished reply when its conversation still selects it', async () => {
		await loadActive(makeConversation({ currNode: 'user-msg' }), []);
		getConversationMock.mockResolvedValue(makeConversation({ currNode: 'reply' }));

		await conversationsStore.settleCurrentNode('conv-1', 'reply');

		expect(conversationsStore.activeConversation?.currNode).toBe('reply');
	});
});
